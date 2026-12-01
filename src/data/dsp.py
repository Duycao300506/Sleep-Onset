"""DSP nhân quả cho Track 03: lọc, làm sạch, QC và chuẩn hoá theo từng bản ghi.

Lúc chấm, mô hình nhận tín hiệu thô (1, 4, 640) µV, từng cửa sổ một, theo thứ
tự thời gian. Mọi khâu ở đây chỉ dùng mẫu hiện tại và quá khứ, nên cùng một code
chạy được cả offline (xuất dữ liệu train) lẫn trong ``submission.py``:

    pre = StreamingPreprocessor()
    pre.reset()                      # gọi trong reset_state() của model
    x_model = pre(x_raw_window)      # (4, 640) µV thô -> (4, 640) đã chuẩn hoá

Không dùng ``filtfilt`` hay ``mne.filter`` mặc định (lọc pha 0 dùng tương lai).
"""

from __future__ import annotations

import numpy as np
from scipy import signal

from configs import Config

FS = Config.FS
EPS = 1e-8

# Tham số mặc định. Đổi ở đây thì phải chép y nguyên sang submission.py.
HIGHPASS_HZ = 0.5
LOWPASS_HZ = 45.0
NOTCH_HZ = (50.0, 60.0)
NOTCH_Q = 30.0
CLIP_UV = 300.0  # kẹp mềm: x -> CLIP * tanh(x / CLIP)
NORM_ALPHA = 0.05  # EMA của biên độ, khoảng 20 cửa sổ (~100 s)
NORM_MIN_UV = 1.0  # sàn biên độ để không chia cho ~0 khi tín hiệu phẳng

QC = dict(
    flat_std_uv=0.5,  # std < 0.5 µV: mất tiếp xúc / phẳng
    large_abs_uv=500.0,  # ngưỡng biên độ lớn của dataset
    large_frac=0.01,  # > 1 % mẫu vượt ngưỡng
    ptp_uv=1000.0,  # peak-to-peak lớn: cử động, bật điện cực
    emg_ratio=0.5,  # công suất 30-45 Hz / 0.5-45 Hz
    kurtosis=15.0,  # gai nhọn
    min_bad_channels=2,  # cửa sổ xấu nếu >= 2/4 kênh xấu
)


def design_sos(fs: float = FS) -> np.ndarray:
    """High-pass Butterworth bậc 2 + notch 50/60 Hz + low-pass Butterworth bậc 4."""
    sos = [signal.butter(2, HIGHPASS_HZ, "highpass", fs=fs, output="sos")]
    for f0 in NOTCH_HZ:
        b, a = signal.iirnotch(f0, NOTCH_Q, fs=fs)
        sos.append(signal.tf2sos(b, a))
    sos.append(signal.butter(4, LOWPASS_HZ, "lowpass", fs=fs, output="sos"))
    return np.vstack(sos)


class CausalFilter:
    """Lọc IIR nhân quả, giữ trạng thái ``zi`` giữa các lần gọi."""

    def __init__(self, fs: float = FS):
        self.sos = design_sos(fs)
        self._zi_unit = signal.sosfilt_zi(self.sos)  # (n_sections, 2)
        self.zi = None

    def reset(self) -> None:
        self.zi = None

    def __call__(self, x: np.ndarray) -> np.ndarray:
        x = np.asarray(x, dtype=np.float64)
        if self.zi is None:
            # Khởi tạo trạng thái ổn định theo mẫu đầu tiên -> không có bước nhảy DC.
            self.zi = self._zi_unit[:, None, :] * x[None, :, :1]
        y, self.zi = signal.sosfilt(self.sos, x, axis=-1, zi=self.zi)
        return y


def repair_nonfinite(
    x: np.ndarray, last: np.ndarray | None = None
) -> tuple[np.ndarray, np.ndarray]:
    """Thay NaN/inf bằng giá trị hợp lệ gần nhất trước đó (nhân quả).

    Trả về (x đã sửa, giá trị cuối cùng của mỗi kênh để nối sang cửa sổ sau).
    """
    x = np.array(x, dtype=np.float64, copy=True)
    last = np.zeros(x.shape[0]) if last is None else np.asarray(last, dtype=np.float64)
    bad = ~np.isfinite(x)
    if bad.any():
        for c in np.flatnonzero(bad.any(axis=1)):
            row, fill = x[c], last[c]
            for i in range(row.size):
                if np.isfinite(row[i]):
                    fill = row[i]
                else:
                    row[i] = fill
    return x, x[:, -1].copy()


def soft_clip(x: np.ndarray, clip: float = CLIP_UV) -> np.ndarray:
    return clip * np.tanh(x / clip)


def preprocess_signal(x_raw: np.ndarray, clip: bool = True) -> np.ndarray:
    """Offline: (C, N) µV thô -> (C, N) µV đã sửa NaN, lọc nhân quả (và kẹp mềm).

    QC phải chạy trên bản ``clip=False``: sau khi kẹp ±300 µV thì các ngưỡng
    500 µV / 1000 µV peak-to-peak không bao giờ bị vượt.
    Kết quả trùng với gọi :class:`StreamingPreprocessor` (bước lọc) từng cửa sổ.
    """
    x, _ = repair_nonfinite(x_raw)
    xf = CausalFilter()(x)
    return (soft_clip(xf) if clip else xf).astype(np.float32)


# --------------------------------------------------------------------------
# Kiểm soát chất lượng
# --------------------------------------------------------------------------
def window_qc(xw: np.ndarray, x_raw_w: np.ndarray | None = None, fs: float = FS) -> dict:
    """QC cho các cửa sổ đã lọc ``xw[W, C, T]``.

    Trả về dict các mảng (W, C) và ``bad`` (W,), ``n_bad`` (W,).
    ``x_raw_w`` (tuỳ chọn) dùng để phát hiện NaN/inf trong tín hiệu gốc.
    """
    xw = np.asarray(xw, dtype=np.float64)
    xc = xw - xw.mean(-1, keepdims=True)
    std = xc.std(-1)
    ptp = np.ptp(xw, axis=-1)
    frac_large = (np.abs(xc) > QC["large_abs_uv"]).mean(-1)
    kurt = (xc**4).mean(-1) / (std**4 + EPS) - 3.0
    f, p = signal.welch(xw, fs=fs, nperseg=256, noverlap=128, axis=-1)
    df = f[1] - f[0]
    tot = p[..., (f >= 0.5) & (f < 45)].sum(-1) * df
    emg = p[..., (f >= 30) & (f < 45)].sum(-1) * df / (tot + EPS)
    nonfinite = np.zeros_like(std, dtype=bool) if x_raw_w is None else ~np.isfinite(x_raw_w).all(-1)
    bad_ch = (
        (std < QC["flat_std_uv"])
        | (frac_large > QC["large_frac"])
        | (ptp > QC["ptp_uv"])
        | (emg > QC["emg_ratio"])
        | (kurt > QC["kurtosis"])
        | nonfinite
    )
    n_bad = bad_ch.sum(-1)
    return dict(
        std=std.astype(np.float32),
        ptp=ptp.astype(np.float32),
        emg_ratio=emg.astype(np.float32),
        kurtosis=kurt.astype(np.float32),
        bad_ch=bad_ch,
        n_bad=n_bad.astype(np.int8),
        bad=n_bad >= QC["min_bad_channels"],
    )


# --------------------------------------------------------------------------
# Chuẩn hoá theo từng bản ghi, nhân quả
# --------------------------------------------------------------------------
def robust_scale(xw: np.ndarray) -> np.ndarray:
    """Độ lệch chuẩn ước lượng bằng MAD cho mỗi (cửa sổ, kênh): (..., C, T) -> (..., C)."""
    med = np.median(xw, axis=-1, keepdims=True)
    return 1.4826 * np.median(np.abs(xw - med), axis=-1)


class RunningNormalizer:
    """Chia mỗi kênh cho EMA của biên độ, chỉ cập nhật bằng cửa sổ tốt.

    Cửa sổ đầu tiên khởi tạo thang đo; cửa sổ xấu dùng lại thang đo cũ.
    """

    def __init__(self, alpha: float = NORM_ALPHA):
        self.alpha = alpha
        self.scale = None

    def reset(self) -> None:
        self.scale = None

    def __call__(self, xw: np.ndarray, bad: bool = False) -> np.ndarray:
        s = np.maximum(robust_scale(xw), NORM_MIN_UV)
        if self.scale is None:
            self.scale = s
        elif not bad:
            self.scale = (1 - self.alpha) * self.scale + self.alpha * s
        return xw / self.scale[:, None]


def causal_normalize(
    X: np.ndarray, bad: np.ndarray, alpha: float = NORM_ALPHA
) -> tuple[np.ndarray, np.ndarray]:
    """Phiên bản cho cả chuỗi ``X[W, C, T]``: trả về (X chuẩn hoá, scale[W, C]).

    Kết quả trùng với gọi :class:`RunningNormalizer` lần lượt từng cửa sổ, nên
    dùng được trong Dataset với điểm bắt đầu ngẫu nhiên.
    """
    s = np.maximum(robust_scale(X), NORM_MIN_UV)
    scale = np.empty_like(s)
    cur = s[0]
    for i in range(len(X)):
        if i > 0 and not bad[i]:
            cur = (1 - alpha) * cur + alpha * s[i]
        scale[i] = cur
    return (X / scale[:, :, None]).astype(np.float32), scale.astype(np.float32)


class StreamingPreprocessor:
    """Toàn bộ chuỗi DSP cho 1 cửa sổ lúc suy luận (dùng trong submission.py).

    raw (C, 640) -> sửa NaN -> lọc nhân quả -> kẹp mềm -> QC -> chuẩn hoá chạy.
    """

    def __init__(self, normalize: bool = True):
        self.filter = CausalFilter()
        self.norm = RunningNormalizer() if normalize else None
        self.last = None
        self.n_seen = 0

    def reset(self) -> None:
        self.filter.reset()
        if self.norm is not None:
            self.norm.reset()
        self.last = None
        self.n_seen = 0

    def __call__(self, x_raw: np.ndarray) -> tuple[np.ndarray, dict]:
        x, self.last = repair_nonfinite(x_raw, self.last)
        xf = self.filter(x)
        qc = window_qc(xf[None], np.asarray(x_raw)[None])  # QC trước khi kẹp
        qc = {k: v[0] for k, v in qc.items()}
        xf = soft_clip(xf)
        out = xf if self.norm is None else self.norm(xf, bool(qc["bad"]))
        self.n_seen += 1
        qc["elapsed_s"] = 5.0 * self.n_seen
        return out.astype(np.float32), qc
