"""
T9 — Trích xuất đặc trưng sóng não EEG (Welch PSD, Time/Hjorth, Asymmetry & Causal EMA)
Đọc trực tiếp dữ liệu BrainVision (.vhdr/.eeg) từ thư mục BIDS nm000287.

Cách chạy chuẩn (có lọc nhân quả 0.5-30 Hz):
    python -m src.baseline.t9_features --data_dir "D:/path/to/nm000287"

Nếu dữ liệu đầu vào đã được nhóm Phần 1 lọc sạch trước:
    python -m src.baseline.t9_features --data_dir "D:/path/to/clean_bids" --no_filter
"""

import argparse
import sys
from pathlib import Path

import mne
import numpy as np
import pandas as pd
from scipy.signal import butter, sosfilt, sosfilt_zi, welch
from scipy.stats import kurtosis
from tqdm import tqdm

# Đảm bảo import được configs.py kể cả khi bấm nút Play (▶) trong VS Code
ROOT_DIR = Path(__file__).resolve().parents[2]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from configs import Config  # noqa: E402
from src.baseline.t8_dummy import load_sessions_table  # noqa: E402

CHANNEL_NAMES = getattr(Config, "CHANNEL_NAMES", ["TP9", "AF7", "AF8", "TP10"])

BANDS = {
    "delta": (0.5, 4.0),
    "theta": (4.0, 8.0),
    "alpha": (8.0, 12.0),
    "sigma": (12.0, 16.0),  # Thoi ngủ (sleep spindles) — đặc trưng giai đoạn N2
    "beta": (16.0, 30.0),
}


def causal_bandpass_filter(
    data: np.ndarray, sfreq: int, l_freq: float = 0.5, h_freq: float = 30.0
) -> np.ndarray:
    """
    Lọc thông dải nhân quả (forward-only Butterworth SOS) để khử trôi nền DC
    và nhiễu điện lưới 50/60 Hz mà tuyệt đối không nhìn dữ liệu tương lai.
    """
    nyq = 0.5 * sfreq
    high = min(h_freq, nyq - 1.0)
    sos = butter(4, [l_freq / nyq, high / nyq], btype="bandpass", output="sos")
    zi_base = sosfilt_zi(sos)

    filtered = np.empty_like(data, dtype=np.float64)
    for ch_idx in range(data.shape[0]):
        zi = zi_base * data[ch_idx, 0]
        filtered[ch_idx], _ = sosfilt(sos, data[ch_idx], zi=zi)
    return filtered


def extract_recording_features(
    vhdr_path: Path, n2_onset: float, apply_filter: bool = True
) -> pd.DataFrame | None:
    """
    Đọc 1 file BrainVision (.vhdr/.eeg), cắt cửa sổ 5s đến đúng mốc n2_onset
    và tính bảng đặc trưng hoàn toàn nhân quả (không dùng tương lai).
    """
    raw = mne.io.read_raw_brainvision(vhdr_path, preload=True, verbose=False)
    raw.pick(CHANNEL_NAMES)

    sfreq = int(round(raw.info["sfreq"]))
    win_len = Config.WINDOW_SEC * sfreq  # 640 mẫu (5s x 128 Hz)

    # Đổi đơn vị từ Volt (V) sang microvolt (uV) và xử lý giá trị lỗi
    data = np.nan_to_num(raw.get_data() * 1e6, nan=0.0, posinf=0.0, neginf=0.0)
    n_win = min(int(n2_onset // Config.WINDOW_SEC), data.shape[1] // win_len)
    if n_win <= 0:
        return None

    # Cắt đúng phần dữ liệu trước n2_onset rồi mới lọc nhân quả
    trimmed = data[:, : n_win * win_len]
    if apply_filter:
        trimmed = causal_bandpass_filter(trimmed, sfreq=sfreq, l_freq=0.5, h_freq=30.0)

    # Định hình thành (n_win, 4, 640) không chồng lấn
    windows = trimmed.reshape(len(CHANNEL_NAMES), n_win, win_len).transpose(1, 0, 2)

    # 1. Mật độ phổ công suất (Welch PSD) trong từng cửa sổ 5s
    freqs, psd = welch(windows, fs=sfreq, nperseg=min(256, win_len), axis=-1)
    eps = 1e-12
    total_mask = (freqs >= 0.5) & (freqs <= 30.0)
    total_power = np.sum(psd[:, :, total_mask], axis=-1) + eps

    # Spectral Entropy (độ hỗn loạn phổ: thường giảm dần khi sóng chậm chiếm ưu thế)
    psd_norm = psd[:, :, total_mask] / (
        np.sum(psd[:, :, total_mask], axis=-1, keepdims=True) + eps
    )
    spec_entropy = -np.sum(psd_norm * np.log2(psd_norm + eps), axis=-1)

    feats = {}
    band_raw = {}
    for bname, (f_lo, f_hi) in BANDS.items():
        mask = (freqs >= f_lo) & (freqs <= f_hi)
        bp = np.sum(psd[:, :, mask], axis=-1) + eps
        band_raw[bname] = bp

        log_bp = np.log(bp)
        rel_bp = bp / total_power

        # Trung bình 4 kênh giúp ổn định hơn khi 1 kênh bị lỏng tiếp xúc
        feats[f"mean_{bname}_log"] = np.mean(log_bp, axis=1)
        feats[f"mean_{bname}_rel"] = np.mean(rel_bp, axis=1)
        for c_idx, ch in enumerate(CHANNEL_NAMES):
            feats[f"{ch}_{bname}_log"] = log_bp[:, c_idx]

    # 2. Các tỷ số sóng đặc trưng buồn ngủ, tổng công suất & spectral entropy
    alpha_theta = np.log(band_raw["alpha"] / band_raw["theta"])
    slow_fast = np.log(
        (band_raw["delta"] + band_raw["theta"])
        / (band_raw["alpha"] + band_raw["beta"] + eps)
    )
    feats["mean_alpha_theta"] = np.mean(alpha_theta, axis=1)
    feats["mean_ratio_slow_fast"] = np.mean(slow_fast, axis=1)
    feats["mean_total_power_log"] = np.mean(np.log(total_power), axis=1)
    feats["mean_spec_entropy"] = np.mean(spec_entropy, axis=1)
    for c_idx, ch in enumerate(CHANNEL_NAMES):
        feats[f"{ch}_alpha_theta"] = alpha_theta[:, c_idx]

    # 3. Bất đối xứng bán cầu trái–phải (AF8 - AF7 vùng trán, TP10 - TP9 thái dương)
    ch_to_idx = {ch: i for i, ch in enumerate(CHANNEL_NAMES)}
    if "AF8" in ch_to_idx and "AF7" in ch_to_idx:
        i_r, i_l = ch_to_idx["AF8"], ch_to_idx["AF7"]
        for bname in ("delta", "theta", "alpha"):
            feats[f"asym_frontal_{bname}"] = (
                np.log(band_raw[bname][:, i_r]) - np.log(band_raw[bname][:, i_l])
            )
    if "TP10" in ch_to_idx and "TP9" in ch_to_idx:
        i_r, i_l = ch_to_idx["TP10"], ch_to_idx["TP9"]
        for bname in ("delta", "theta", "alpha"):
            feats[f"asym_temporal_{bname}"] = (
                np.log(band_raw[bname][:, i_r]) - np.log(band_raw[bname][:, i_l])
            )

    # 4. Chỉ số miền thời gian: nhiễu chuyển động/cơ & Hjorth Mobility/Complexity
    win_centered = windows - np.mean(windows, axis=-1, keepdims=True)
    std_val = np.std(win_centered, axis=-1) + eps
    d1 = np.diff(win_centered, axis=-1)
    d2 = np.diff(d1, axis=-1)
    line_len = np.mean(np.abs(d1), axis=-1) + eps
    kurt_val = np.nan_to_num(kurtosis(win_centered, axis=-1), nan=0.0, posinf=0.0, neginf=0.0)

    var0 = np.var(win_centered, axis=-1) + eps
    var1 = np.var(d1, axis=-1) + eps
    var2 = np.var(d2, axis=-1) + eps
    hjorth_mobility = np.sqrt(var1 / var0)
    hjorth_complexity = np.sqrt(var2 / var1) / (hjorth_mobility + eps)

    feats["mean_std_log"] = np.mean(np.log(std_val), axis=1)
    feats["mean_linelen_log"] = np.mean(np.log(line_len), axis=1)
    feats["max_kurtosis"] = np.max(np.clip(kurt_val, -10.0, 50.0), axis=1)
    feats["mean_hjorth_mobility"] = np.mean(hjorth_mobility, axis=1)
    feats["mean_hjorth_complexity"] = np.mean(hjorth_complexity, axis=1)

    df_rec = pd.DataFrame(feats)

    # 5. Ngữ cảnh quá khứ nhân quả (Causal EMA 1 phút = 12 cửa sổ, 3 phút = 36 cửa sổ)
    # Reset hoàn toàn cho từng buổi ngủ, tuyệt đối không nhìn tương lai
    ema_cols = [
        "mean_delta_log",
        "mean_theta_log",
        "mean_alpha_log",
        "mean_sigma_log",
        "mean_beta_log",
        "mean_alpha_theta",
        "mean_ratio_slow_fast",
        "mean_spec_entropy",
        "mean_std_log",
    ]
    for col in ema_cols:
        df_rec[f"{col}_ema1m"] = df_rec[col].ewm(span=12, adjust=False).mean()
        df_rec[f"{col}_ema3m"] = df_rec[col].ewm(span=36, adjust=False).mean()

    # 6. Đồng hồ đếm thời gian đã nằm (cuối cửa sổ) và đáp án mục tiêu
    elapsed = np.arange(1, n_win + 1, dtype=np.float64) * Config.WINDOW_SEC
    df_rec["elapsed_time"] = elapsed
    df_rec["y"] = np.clip(n2_onset - elapsed, 0.0, Config.TARGET_CAP_SEC)
    return df_rec


def run_t9(data_dir: Path, out_file: Path, apply_filter: bool = True):
    out_file.parent.mkdir(parents=True, exist_ok=True)
    sessions = load_sessions_table(data_dir)

    all_dfs = []
    skipped = 0

    for row in tqdm(sessions.itertuples(index=False), total=len(sessions), desc="Extracting T9"):
        sub_id = row.participant_id
        ses_id = str(row.session_id)
        vhdr = data_dir / sub_id / ses_id / "eeg" / f"{sub_id}_{ses_id}_task-sleeponset_eeg.vhdr"

        if not vhdr.exists():
            skipped += 1
            continue

        df_rec = extract_recording_features(
            vhdr, float(row.n2_onset), apply_filter=apply_filter
        )
        if df_rec is None:
            skipped += 1
            continue

        df_rec["participant_id"] = sub_id
        df_rec["recording_id"] = row.recording_id
        df_rec["split"] = row.split
        df_rec["n2_onset"] = float(row.n2_onset)
        all_dfs.append(df_rec)

    if not all_dfs:
        raise RuntimeError(f"No recordings extracted from: {data_dir}")

    full_df = pd.concat(all_dfs, ignore_index=True)
    full_df.replace([np.inf, -np.inf], np.nan, inplace=True)
    full_df.to_csv(out_file, index=False, compression="gzip")

    meta_cols = {"participant_id", "recording_id", "split", "n2_onset", "y"}
    n_feats = len([c for c in full_df.columns if c not in meta_cols])
    print(
        f"\nT9 COMPLETE! Extracted {len(full_df):,} 5s windows from "
        f"{len(all_dfs)} recordings (skipped {skipped})."
    )
    print(f"Feature count (incl. elapsed_time): {n_feats}")
    print(f"Remaining NaN values              : {int(full_df.isna().sum().sum())}")
    print(f"Saved feature table to            : {out_file}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Chạy T9: Trích xuất đặc trưng sóng não EEG")
    parser.add_argument(
        "--data_dir",
        type=Path,
        required=True,
        help="Đường dẫn tới thư mục nm000287 chứa sub-001..sub-203",
    )
    parser.add_argument(
        "--out_file",
        type=Path,
        default=Path("data_cache/eeg_features.csv.gz"),
        help="Nơi lưu bảng đặc trưng (KHÔNG push file này lên GitHub)",
    )
    parser.add_argument(
        "--no_filter",
        action="store_true",
        help="Bỏ qua bước lọc thông dải 0.5-30 Hz nếu dữ liệu đã được lọc sạch sẵn",
    )
    args = parser.parse_args()
    run_t9(args.data_dir, args.out_file, apply_filter=not args.no_filter)