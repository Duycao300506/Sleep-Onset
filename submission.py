"""Submission & Real-Time Streaming Demo cho Track 03 — Sleep Onset Prediction.

Đóng gói hoàn chỉnh chuỗi suy luận 100% nhân quả khớp tuyệt đối lúc huấn luyện:
    1. `StreamingPreprocessor` (`src/data/dsp.py`):
       sửa NaN/inf -> lọc SOS nhân quả (HP 0.5 Hz + Notch 50/60 Hz + LP 45 Hz, giữ `zi`)
       -> kiểm soát chất lượng QC (`bad`) -> kẹp mềm ±300 µV -> chuẩn hóa chạy MAD (`RunningNormalizer`).
    2. Ensemble 5 fold `CNNCausalGRU` (`src/deep_learning/t12_cnn_gru.py`):
       mã hóa cửa sổ 5 giây (4 kênh × 640 mẫu) -> nối đặc trưng nhân quả `aux = [elapsed/600, bad]`
       (tự nhận diện `aux_dim=2` hoặc `aux_dim=0` từ checkpoint) -> Causal GRU giữ `hidden_state`
       -> trung bình dự đoán các fold và kẹp về `[0, 600]` giây.

Giao diện chấm điểm chuẩn Track 03 / NeuralBench:
    model = SleepOnsetSubmission(checkpoints="checkpoints")
    model.reset_state()
    pred = model.predict(x_raw_uv)   # x_raw_uv: (1, 4, 640) µV thô -> Tensor (1,) trong [0, 600]

Chạy Demo đếm ngược thời gian thực tới N2:
    python submission.py --demo --bids_dir "<đường_dẫn_nm000287>" --checkpoints checkpoints
    python submission.py --demo --bids_dir "<đường_dẫn_nm000287>" --rec_id sub-002_ses-001 --delay 0.05
    python submission.py --demo --synthetic --allow_random_init

Đóng gói 5 file fold thành 1 file trọng số duy nhất (tiện nộp Codabench):
    python submission.py --bundle --checkpoints checkpoints --bundle_out checkpoints/submission_weights.pt
"""

from __future__ import annotations

import argparse
import re
import sys
import time
from collections.abc import Sequence
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

ROOT_DIR = Path(__file__).resolve().parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from configs import Config  # noqa: E402
from src.data.bids import build_labels, read_recording, read_vhdr_header  # noqa: E402
from src.data.dsp import StreamingPreprocessor  # noqa: E402
from src.deep_learning.t12_cnn_gru import CNNCausalGRU  # noqa: E402
from src.eval.wbmae import compute_recording_wbmae  # noqa: E402

BUNDLE_FORMAT = "sleep_onset_t12_ensemble_v1"
DEFAULT_CHECKPOINT_DIR = ROOT_DIR / "checkpoints"
DEFAULT_BUNDLE_NAME = "submission_weights.pt"


def _natural_sort_key(path: Path) -> list[int | str]:
    """Sắp xếp tự nhiên theo số fold (fold0, fold1, ..., fold10)."""
    return [int(tok) if tok.isdigit() else tok.lower() for tok in re.split(r"(\d+)", path.name)]


def infer_model_kwargs_from_state_dict(state_dict: dict[str, torch.Tensor]) -> dict[str, int | float]:
    """Tự suy ra siêu tham số kiến trúc `CNNCausalGRU` từ `state_dict` đã lưu.

    Hỗ trợ tự động cả bản có `aux` (`aux_dim=2`) lẫn bản thuần EEG (`aux_dim=0`)
    và mọi kích thước `d_model`, `gru_hidden`, `gru_layers`.
    """
    required = ("encoder.net.0.weight", "feat_norm.weight", "gru.weight_ih_l0", "out_norm.weight")
    missing = [k for k in required if k not in state_dict]
    if missing:
        raise KeyError(f"Checkpoint không phải CNNCausalGRU hợp lệ, thiếu khóa: {missing}")

    in_channels = int(state_dict["encoder.net.0.weight"].shape[1])
    d_model = int(state_dict["feat_norm.weight"].shape[0])
    gru_hidden = int(state_dict["out_norm.weight"].shape[0])
    gru_input_dim = int(state_dict["gru.weight_ih_l0"].shape[1])
    aux_dim = gru_input_dim - d_model
    if aux_dim < 0:
        raise ValueError(
            f"Kích thước đầu vào GRU ({gru_input_dim}) nhỏ hơn d_model ({d_model})."
        )

    gru_layers = sum(1 for k in state_dict if k.startswith("gru.weight_ih_l"))
    if gru_layers < 1:
        raise ValueError("Không tìm thấy trọng số lớp GRU trong state_dict.")

    return {
        "in_channels": in_channels,
        "d_model": d_model,
        "gru_hidden": gru_hidden,
        "gru_layers": gru_layers,
        "aux_dim": aux_dim,
        "dropout": 0.0,
    }


def discover_checkpoints(
    checkpoint_source: str | Path | Sequence[str | Path] | None = None,
) -> list[Path]:
    """Tìm danh sách file checkpoint `.pt` hợp lệ theo thứ tự fold."""
    if checkpoint_source is None:
        checkpoint_source = DEFAULT_CHECKPOINT_DIR

    if isinstance(checkpoint_source, (str, Path)):
        path = Path(checkpoint_source)
        if path.is_file():
            return [path]
        if path.is_dir():
            fold_ckpts = sorted(path.glob("t12_fold*_best.pt"), key=_natural_sort_key)
            if fold_ckpts:
                return fold_ckpts
            bundle_path = path / DEFAULT_BUNDLE_NAME
            if bundle_path.is_file():
                return [bundle_path]
            other_pt = sorted(
                (p for p in path.glob("*.pt") if not p.name.startswith("t11_")),
                key=_natural_sort_key,
            )
            return other_pt
        return []

    paths = [Path(p) for p in checkpoint_source]
    missing = [str(p) for p in paths if not p.is_file()]
    if missing:
        raise FileNotFoundError(f"Không tìm thấy checkpoint: {missing}")
    return paths


def _load_models_from_file(ckpt_path: Path) -> list[CNNCausalGRU]:
    """Nạp 1 model từ `state_dict` đơn lẻ hoặc nhiều model từ file bundle."""
    payload = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    models: list[CNNCausalGRU] = []

    if isinstance(payload, dict) and payload.get("format") == BUNDLE_FORMAT:
        entries = payload.get("models", [])
        if not entries:
            raise ValueError(f"File bundle rỗng: {ckpt_path}")
        for entry in entries:
            state_dict = entry["state_dict"]
            cfg = entry.get("config") or infer_model_kwargs_from_state_dict(state_dict)
            model = CNNCausalGRU(**cfg)
            model.load_state_dict(state_dict)
            model.eval()
            models.append(model)
        return models

    if isinstance(payload, dict) and "state_dict" in payload and isinstance(payload["state_dict"], dict):
        state_dict = payload["state_dict"]
    elif isinstance(payload, dict):
        state_dict = payload
    else:
        raise ValueError(f"Định dạng checkpoint không hỗ trợ: {ckpt_path}")

    cfg = infer_model_kwargs_from_state_dict(state_dict)
    model = CNNCausalGRU(**cfg)
    model.load_state_dict(state_dict)
    model.eval()
    models.append(model)
    return models


def bundle_checkpoints(
    checkpoint_source: str | Path | Sequence[str | Path],
    out_path: str | Path,
) -> Path:
    """Gộp nhiều file `t12_fold*_best.pt` thành 1 file trọng số duy nhất (`submission_weights.pt`)."""
    ckpt_paths = discover_checkpoints(checkpoint_source)
    if not ckpt_paths:
        raise FileNotFoundError(f"Không tìm thấy file checkpoint T12 nào tại: {checkpoint_source}")

    entries = []
    for path in ckpt_paths:
        payload = torch.load(path, map_location="cpu", weights_only=True)
        if isinstance(payload, dict) and payload.get("format") == BUNDLE_FORMAT:
            entries.extend(payload["models"])
            continue
        state_dict = payload["state_dict"] if "state_dict" in payload else payload
        cfg = infer_model_kwargs_from_state_dict(state_dict)
        entries.append(
            {
                "name": path.name,
                "config": {k: int(v) if isinstance(v, int) else float(v) for k, v in cfg.items()},
                "state_dict": state_dict,
            }
        )

    out_file = Path(out_path)
    out_file.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"format": BUNDLE_FORMAT, "models": entries}, out_file)
    return out_file


class SleepOnsetSubmission(nn.Module):
    """Mô hình suy luận streaming hoàn chỉnh cho Track 03 Sleep Onset Prediction.

    Kết hợp bộ tiền xử lý nhân quả `StreamingPreprocessor` và ensemble `CNNCausalGRU`
    (mặc định 5 fold). Tuân thủ đầy đủ giao diện Track 03:
        - `predict(X)`: nhận EEG thô `(1, 4, 640)` µV -> trả về Tensor `(1,)` trong `[0, 600]`.
        - `reset_state()`: xóa toàn bộ trạng thái bộ lọc SOS, chuẩn hóa chạy, đồng hồ `n_seen` và GRU.
        - `copy.deepcopy(model)`: hoạt động an toàn cả trước, trong và sau khi chạy streaming.
    """

    def __init__(
        self,
        checkpoints: str | Path | Sequence[str | Path] | None = None,
        models: Sequence[CNNCausalGRU] | None = None,
        device: str | torch.device | None = None,
        allow_random_init: bool = False,
        default_aux_dim: int = 2,
    ) -> None:
        super().__init__()
        self.preprocessor = StreamingPreprocessor(normalize=True)

        loaded_models: list[CNNCausalGRU] = []
        if models is not None:
            loaded_models = list(models)
        else:
            ckpt_paths = discover_checkpoints(checkpoints)
            for path in ckpt_paths:
                loaded_models.extend(_load_models_from_file(path))
            if not loaded_models:
                if allow_random_init:
                    loaded_models = [CNNCausalGRU(aux_dim=default_aux_dim)]
                else:
                    raise FileNotFoundError(
                        f"Không tìm thấy checkpoint T12 tại '{checkpoints or DEFAULT_CHECKPOINT_DIR}'. "
                        "Hãy truyền đường dẫn chứa t12_fold*_best.pt / submission_weights.pt "
                        "hoặc bật allow_random_init=True để chạy thử."
                    )

        aux_dims = {int(m.aux_dim) for m in loaded_models}
        if len(aux_dims) != 1:
            raise ValueError(f"Các model trong ensemble không đồng nhất aux_dim: {sorted(aux_dims)}")
        aux_dim = aux_dims.pop()
        if aux_dim not in (0, 2):
            raise ValueError(f"Chỉ hỗ trợ aux_dim=0 hoặc aux_dim=2, nhận được {aux_dim}.")

        self.aux_dim = aux_dim
        self.use_aux = aux_dim == 2
        self.models = nn.ModuleList(loaded_models)
        self.last_qc: dict | None = None

        if device is not None:
            self.to(device)
        self.eval()
        self.reset_state()

    @property
    def n_models(self) -> int:
        return len(self.models)

    def _model_device(self) -> torch.device:
        return next(self.models.parameters()).device

    def reset_state(self) -> None:
        """Đặt lại sạch trạng thái bộ lọc IIR, bộ chuẩn hóa chạy và hidden state của tất cả GRU."""
        self.preprocessor.reset()
        for model in self.models:
            model.reset_state()
        self.last_qc = None

    def _to_windows_numpy(
        self, x: torch.Tensor | np.ndarray
    ) -> tuple[np.ndarray, torch.device | None]:
        """Chuẩn hóa đầu vào về mảng NumPy `(N, 4, 640)` (µV thô)."""
        if isinstance(x, torch.Tensor):
            out_device: torch.device | None = x.device
            arr = x.detach().cpu().numpy()
        else:
            out_device = None
            arr = np.asarray(x)

        if arr.ndim == 2:
            arr = arr[None, :, :]
        elif arr.ndim != 3:
            raise ValueError(
                f"Đầu vào phải có shape (1, {Config.IN_CHANNELS}, {Config.SEQ_LEN}) "
                f"hoặc ({Config.IN_CHANNELS}, {Config.SEQ_LEN}), nhận được {arr.shape}."
            )

        if arr.shape[1] != Config.IN_CHANNELS or arr.shape[2] != Config.SEQ_LEN:
            raise ValueError(
                f"Kỳ vọng (N, {Config.IN_CHANNELS}, {Config.SEQ_LEN}), nhận được {arr.shape}."
            )

        return np.asarray(arr, dtype=np.float64), out_device

    def _build_aux_step(self, qc: dict, device: torch.device) -> torch.Tensor | None:
        """Tạo tensor đặc trưng phụ trợ nhân quả `(1, 1, 2)` khớp hệt `train.py`."""
        if not self.use_aux:
            return None
        elapsed_norm = min(max(float(qc["elapsed_s"]) / float(Config.TARGET_CAP_SEC), 0.0), 2.5)
        bad_flag = 1.0 if bool(qc["bad"]) else 0.0
        return torch.tensor([[[elapsed_norm, bad_flag]]], dtype=torch.float32, device=device)

    @torch.no_grad()
    def predict(self, x: torch.Tensor | np.ndarray) -> torch.Tensor:
        """Suy luận thời gian còn lại tới N2 (giây) cho từng cửa sổ 5s theo đúng thứ tự thời gian.

        Args:
            x: Tensor hoặc ndarray EEG thô đơn vị µV, shape `(1, 4, 640)` (hoặc `(4, 640)` / `(N, 4, 640)`).

        Returns:
            Tensor float32 shape `(N,)` (với 1 cửa sổ là `(1,)`) hữu hạn, đã kẹp về `[0.0, 600.0]`.
        """
        self.eval()
        windows_np, out_device = self._to_windows_numpy(x)
        model_device = self._model_device()

        preds: list[torch.Tensor] = []
        for win_raw in windows_np:
            x_proc, qc = self.preprocessor(win_raw)
            x_proc = np.nan_to_num(x_proc, nan=0.0, posinf=0.0, neginf=0.0)
            self.last_qc = qc

            x_step = (
                torch.from_numpy(x_proc)
                .to(device=model_device, dtype=torch.float32)
                .unsqueeze(0)
                .unsqueeze(0)
            )
            aux_step = self._build_aux_step(qc, model_device)

            fold_outputs = [
                model.predict(
                    x_step,
                    use_stored_state=True,
                    detach_state=True,
                    aux=aux_step,
                ).reshape(-1)[0]
                for model in self.models
            ]
            pred_val = torch.stack(fold_outputs).mean()
            if not torch.isfinite(pred_val):
                pred_val = torch.tensor(0.0, dtype=torch.float32, device=model_device)
            pred_val = torch.clamp(pred_val, min=0.0, max=float(Config.TARGET_CAP_SEC))
            preds.append(pred_val)

        result = torch.stack(preds).to(dtype=torch.float32)
        if out_device is not None and result.device != out_device:
            result = result.to(out_device)
        return result

    def forward(self, x: torch.Tensor | np.ndarray) -> torch.Tensor:
        return self.predict(x)


# Alias chuẩn thuận tiện khi các harness bên ngoài tìm tên `SubmissionModel` hoặc `load_submission`.
SubmissionModel = SleepOnsetSubmission


def load_submission(
    checkpoints: str | Path | Sequence[str | Path] | None = None,
    device: str | torch.device | None = None,
    allow_random_init: bool = False,
) -> SleepOnsetSubmission:
    """Hàm factory tạo `SleepOnsetSubmission` đã sẵn sàng gọi `reset_state()` & `predict()`."""
    return SleepOnsetSubmission(
        checkpoints=checkpoints,
        device=device,
        allow_random_init=allow_random_init,
    )


# ------------------------------------------------------------------------------
# Demo đếm ngược thời gian thực tới thời điểm bắt đầu ngủ N2
# ------------------------------------------------------------------------------
def _generate_synthetic_recording(
    n2_onset_s: float = 450.0,
    seed: int = Config.SEED,
) -> tuple[np.ndarray, float, str]:
    """Sinh 1 bản ghi EEG giả lập 4 kênh (µV) có dịch chuyển alpha -> theta trước N2."""
    rng = np.random.default_rng(seed)
    n_win = int(n2_onset_s // Config.WINDOW_SEC)
    n_samples = n_win * Config.SEQ_LEN
    t = np.arange(n_samples, dtype=np.float64) / float(Config.FS)
    progress = t / max(n2_onset_s, 1.0)

    # Càng gần N2: alpha (10 Hz) giảm, theta (6 Hz) và delta (2 Hz) tăng dần
    alpha_amp = 22.0 * (1.0 - 0.7 * progress)
    theta_amp = 6.0 + 18.0 * progress
    delta_amp = 4.0 + 14.0 * (progress**2)
    base_wave = (
        alpha_amp * np.sin(2 * np.pi * 10.0 * t)
        + theta_amp * np.sin(2 * np.pi * 6.0 * t)
        + delta_amp * np.sin(2 * np.pi * 2.0 * t)
        + 8.0 * np.sin(2 * np.pi * 60.0 * t)
    )
    x_uv = (
        base_wave[None, :]
        + 250.0
        + rng.normal(0.0, 8.0, size=(Config.IN_CHANNELS, n_samples))
    ).astype(np.float32)
    return x_uv, float(n2_onset_s), "synthetic_demo_sub-000_ses-001"


def _load_vhdr_recording(vhdr_file: Path, n2_onset: float | None = None) -> tuple[np.ndarray, float | None, str]:
    """Đọc trực tiếp 1 file BrainVision `.vhdr` thô (đơn vị µV)."""
    h = read_vhdr_header(vhdr_file)
    if (
        h.get("binary_format") != "IEEE_FLOAT_32"
        or h.get("orientation", "MULTIPLEXED") != "MULTIPLEXED"
    ):
        raise NotImplementedError(f"{vhdr_file.name}: định dạng {h.get('binary_format')} chưa hỗ trợ.")
    raw = np.fromfile(h["data_file"], dtype="<f4").reshape(-1, h["n_channels"]).T
    order = [h["channels"].index(c) for c in Config.CHANNEL_NAMES]
    to_uv = {"µV": 1.0, "μV": 1.0, "uV": 1.0, "mV": 1e3, "V": 1e6}
    x = raw[order].astype(np.float32)
    for idx, ch_idx in enumerate(order):
        x[idx] *= to_uv[h["units"][ch_idx]]

    if n2_onset is None:
        events_file = Path(str(vhdr_file).replace("_eeg.vhdr", "_events.tsv"))
        if events_file.is_file():
            import pandas as pd

            ev = pd.read_csv(events_file, sep="\t", encoding="utf-8-sig")
            ev = ev[ev["trial_type"] == "n2_onset"]
            if len(ev):
                n2_onset = float(ev["onset"].min())

    if n2_onset is not None:
        n_win = int(np.floor(n2_onset * Config.FS / Config.SEQ_LEN + 1e-9))
        x = x[:, : n_win * Config.SEQ_LEN]
    else:
        n_win = x.shape[1] // Config.SEQ_LEN
        x = x[:, : n_win * Config.SEQ_LEN]

    rec_id = vhdr_file.stem.replace("_task-sleeponset_eeg", "")
    return x, n2_onset, rec_id


def _load_bids_recording_for_demo(
    bids_dir: Path,
    rec_id: str | None = None,
) -> tuple[np.ndarray, float, str, str]:
    """Chọn và đọc 1 bản ghi từ thư mục BIDS nm000287 (ưu tiên tập test nếu không chỉ định)."""
    labels = build_labels(bids_dir)
    if rec_id is not None:
        match = labels[labels["rec_id"] == rec_id]
        if match.empty:
            sample_ids = labels["rec_id"].head(5).tolist()
            raise ValueError(f"Không tìm thấy rec_id='{rec_id}'. Ví dụ hợp lệ: {sample_ids}")
        row = match.iloc[0]
    else:
        test_rows = labels[labels["split"] == "test"]
        pool = test_rows if not test_rows.empty else labels
        mid_pool = pool[(pool["n2_onset"] >= 300.0) & (pool["n2_onset"] <= 900.0)]
        chosen = mid_pool if not mid_pool.empty else pool
        row = chosen.iloc[len(chosen) // 2]

    x_uv = read_recording(bids_dir, row, crop_to_n2=True)
    return x_uv, float(row["n2_onset"]), str(row["rec_id"]), str(row["split"])


def _sleep_status_label(pred_s: float) -> str:
    """Nhãn trạng thái thân thiện theo 4 bin W-bMAE."""
    if pred_s < 40.0:
        return "VERY CLOSE TO N2 (<40s)"
    if pred_s < 90.0:
        return "Approaching N2 (40-90s)"
    if pred_s < 300.0:
        return "Drowsy (90-300s)"
    return "Awake (>300s)"


def _save_demo_plot(
    out_plot: Path,
    rec_id: str,
    elapsed_arr: np.ndarray,
    y_pred: np.ndarray,
    bad_flags: np.ndarray,
    y_true: np.ndarray | None,
    wbmae: float | None,
    mean_ms: float,
    n_models: int,
    trim_start_s: float = 0.0,
) -> Path:
    """Vẽ biểu đồ đường đếm ngược thời gian thực tới giấc ngủ N2."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    out_plot.parent.mkdir(parents=True, exist_ok=True)

    fig, ax = plt.subplots(figsize=(10.5, 5.2))

    # Tô vùng trọng số bin W-bMAE
    ax.axhspan(0, 40, color="#ef4444", alpha=0.10, label="Bin [0-40s) (w=10)")
    ax.axhspan(40, 90, color="#f97316", alpha=0.08, label="Bin [40-90s) (w=5)")
    ax.axhspan(90, 300, color="#eab308", alpha=0.05, label="Bin [90-300s) (w=3)")

    # Tô các cửa sổ bị nhiễu theo QC
    first_bad = True
    for t_end, is_bad in zip(elapsed_arr, bad_flags, strict=True):
        if is_bad:
            ax.axvspan(
                t_end - Config.WINDOW_SEC,
                t_end,
                color="#94a3b8",
                alpha=0.25,
                label="QC-Flagged Bad Window" if first_bad else None,
            )
            first_bad = False

    if y_true is not None:
        ax.plot(elapsed_arr, y_true, color="#0f172a", linewidth=2.2, label="Ground Truth (Time-to-N2)")
    ax.plot(
        elapsed_arr,
        y_pred,
        color="#2563eb",
        linewidth=2.0,
        linestyle="-",
        label=f"Streaming Prediction — T12 ({n_models}-fold ensemble)",
    )

    title_parts = [f"Real-Time Streaming Sleep Onset Countdown — {rec_id}"]
    if trim_start_s > 0:
        title_parts.append(f"(first {trim_start_s:.0f}s trimmed — Sealed)")
    if wbmae is not None and np.isfinite(wbmae):
        title_parts.append(f"| W-bMAE = {wbmae:.2f}s")
    title_parts.append(f"| {mean_ms:.1f} ms/window")

    ax.set_title(" ".join(title_parts), fontsize=11.5, fontweight="bold")
    ax.set_xlabel("Elapsed Observation Time (s)")
    ax.set_ylabel("Remaining Time to N2 Sleep Onset (s)")
    ax.set_ylim(-15, Config.TARGET_CAP_SEC + 25)
    ax.grid(True, linestyle="--", alpha=0.35)
    ax.legend(loc="upper right", fontsize=8.5, framealpha=0.92)
    fig.tight_layout()
    fig.savefig(out_plot, dpi=160)
    plt.close(fig)
    return out_plot


def run_demo(
    submission: SleepOnsetSubmission,
    x_uv: np.ndarray,
    rec_id: str,
    n2_onset: float | None = None,
    trim_start_s: float = 0.0,
    delay_s: float = 0.0,
    print_step: int = 1,
    out_plot: Path | None = None,
) -> dict:
    """Chạy mô phỏng streaming từng cửa sổ 5 giây trên 1 bản ghi và in/vẽ kết quả."""
    n_win_total = x_uv.shape[1] // Config.SEQ_LEN
    trim_win = min(max(int(trim_start_s // Config.WINDOW_SEC), 0), max(n_win_total - 1, 0))
    windows_raw = (
        x_uv[:, trim_win * Config.SEQ_LEN : n_win_total * Config.SEQ_LEN]
        .reshape(Config.IN_CHANNELS, n_win_total - trim_win, Config.SEQ_LEN)
        .transpose(1, 0, 2)
    )
    n_win = len(windows_raw)
    if n_win == 0:
        raise ValueError("Recording is shorter than one 5-second window (640 samples).")

    elapsed_arr = np.arange(1, n_win + 1, dtype=np.float64) * float(Config.WINDOW_SEC)
    if n2_onset is not None:
        true_end_times = (np.arange(trim_win, n_win_total, dtype=np.float64) + 1.0) * float(
            Config.WINDOW_SEC
        )
        y_true: np.ndarray | None = np.clip(
            n2_onset - true_end_times, 0.0, float(Config.TARGET_CAP_SEC)
        )
    else:
        y_true = None

    submission.reset_state()
    preds = np.zeros(n_win, dtype=np.float64)
    bad_flags = np.zeros(n_win, dtype=bool)
    latencies_ms = np.zeros(n_win, dtype=np.float64)

    print("=" * 92)
    print(
        f"SLEEP-ONSET STREAMING DEMO | Recording: {rec_id} | "
        f"Model: {submission.n_models}-fold T12 ({'aux' if submission.use_aux else 'EEG-only'})"
    )
    if n2_onset is not None:
        print(
            f"Windows: {n_win} ({n_win * Config.WINDOW_SEC}s) | "
            f"True N2 onset: {n2_onset:.0f}s | Trimmed start: {trim_win * Config.WINDOW_SEC}s"
        )
    print("=" * 92)
    header = (
        f"{'Win':>4} | {'Elapsed':>8} | {'True(s)':>8} | {'Pred(s)':>8} | "
        f"{'Err(s)':>7} | {'QC':>4} | {'Latency':>8} | Status"
    )
    print(header)
    print("-" * 92)

    for idx in range(n_win):
        win_tensor = torch.from_numpy(windows_raw[idx]).unsqueeze(0)  # (1, 4, 640) µV thô
        t0 = time.perf_counter()
        pred_t = submission.predict(win_tensor)
        lat_ms = (time.perf_counter() - t0) * 1000.0

        p_val = float(pred_t.item())
        is_bad = bool(submission.last_qc["bad"]) if submission.last_qc is not None else False
        preds[idx] = p_val
        bad_flags[idx] = is_bad
        latencies_ms[idx] = lat_ms

        should_print = (idx % max(print_step, 1) == 0) or (idx == n_win - 1)
        if should_print:
            if y_true is not None:
                t_str = f"{y_true[idx]:7.1f}s"
                e_str = f"{abs(p_val - y_true[idx]):6.1f}s"
            else:
                t_str = "     N/A"
                e_str = "    N/A"
            qc_str = "BAD" if is_bad else "OK"
            print(
                f"{idx + 1:4d} | {elapsed_arr[idx]:7.0f}s | {t_str} | {p_val:7.1f}s | "
                f"{e_str} | {qc_str:>4} | {lat_ms:6.1f}ms | {_sleep_status_label(p_val)}"
            )

        if delay_s > 0.0:
            time.sleep(delay_s)

    wbmae = float(compute_recording_wbmae(y_true, preds)) if y_true is not None else None
    mean_ms = float(np.mean(latencies_ms))
    p95_ms = float(np.percentile(latencies_ms, 95))

    print("=" * 92)
    summary_parts = [
        f"Completed {n_win} windows",
        f"QC bad: {int(bad_flags.sum())}/{n_win} ({100.0 * bad_flags.mean():.1f}%)",
        f"Mean latency: {mean_ms:.2f} ms/window (p95: {p95_ms:.2f} ms)",
    ]
    if wbmae is not None:
        summary_parts.insert(1, f"W-bMAE: {wbmae:.2f}s")
    print(" | ".join(summary_parts))

    saved_plot: Path | None = None
    if out_plot is not None:
        saved_plot = _save_demo_plot(
            out_plot=out_plot,
            rec_id=rec_id,
            elapsed_arr=elapsed_arr,
            y_pred=preds,
            bad_flags=bad_flags,
            y_true=y_true,
            wbmae=wbmae,
            mean_ms=mean_ms,
            n_models=submission.n_models,
            trim_start_s=float(trim_win * Config.WINDOW_SEC),
        )
        print(f"-> Countdown plot saved to: {saved_plot}")

    return {
        "rec_id": rec_id,
        "n_windows": n_win,
        "wbmae": wbmae,
        "mean_latency_ms": mean_ms,
        "bad_fraction": float(bad_flags.mean()),
        "y_true": y_true,
        "y_pred": preds,
        "plot_path": saved_plot,
    }


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description="Track 03 Sleep Onset Submission — bundle weights & run streaming demo."
    )
    parser.add_argument(
        "--checkpoints",
        type=Path,
        default=DEFAULT_CHECKPOINT_DIR,
        help="Directory containing t12_fold*_best.pt or path to a single .pt file (default: checkpoints).",
    )
    parser.add_argument(
        "--bundle",
        action="store_true",
        help="Bundle fold checkpoints into a single weights file and exit.",
    )
    parser.add_argument(
        "--bundle_out",
        type=Path,
        default=DEFAULT_CHECKPOINT_DIR / DEFAULT_BUNDLE_NAME,
        help="Output path for the bundled weights file when using --bundle.",
    )
    parser.add_argument(
        "--demo",
        action="store_true",
        help="Run a 5-second streaming inference demo on a sample recording.",
    )
    parser.add_argument(
        "--bids_dir",
        type=Path,
        default=None,
        help="Path to BIDS nm000287 root directory containing sub-001..sub-203.",
    )
    parser.add_argument(
        "--rec_id",
        type=str,
        default=None,
        help="Recording ID in BIDS (e.g., sub-002_ses-001). Defaults to a sample test recording.",
    )
    parser.add_argument(
        "--vhdr",
        type=Path,
        default=None,
        help="Load a single BrainVision .vhdr file directly instead of scanning a BIDS directory.",
    )
    parser.add_argument(
        "--n2_onset",
        type=float,
        default=None,
        help="Optional ground-truth N2 onset (seconds) when using --vhdr or --synthetic.",
    )
    parser.add_argument(
        "--synthetic",
        action="store_true",
        help="Run demo on synthetic EEG data (no BIDS dataset required).",
    )
    parser.add_argument(
        "--trim_start_s",
        type=float,
        default=0.0,
        help="Drop the first N seconds of the recording to simulate the Sealed split (e.g., 120).",
    )
    parser.add_argument(
        "--delay",
        type=float,
        default=0.0,
        help="Delay in seconds between printed windows during live demo (e.g., 0.03).",
    )
    parser.add_argument(
        "--step",
        type=int,
        default=1,
        help="Print every N windows to terminal (default: 1 = every 5s window).",
    )
    parser.add_argument(
        "--out_plot",
        type=Path,
        default=None,
        help="Output PNG plot path (default: reports/demo_countdown_<rec_id>.png).",
    )
    parser.add_argument(
        "--no_plot",
        action="store_true",
        help="Disable saving PNG plot during demo.",
    )
    parser.add_argument(
        "--allow_random_init",
        action="store_true",
        help="Allow random weight initialization when checkpoints are absent (dry-run/testing only).",
    )
    parser.add_argument(
        "--device",
        type=str,
        default=None,
        help="Inference device ('cpu' or 'cuda'; auto-detected by default).",
    )
    args = parser.parse_args(argv)

    if args.bundle:
        out_file = bundle_checkpoints(args.checkpoints, args.bundle_out)
        size_mb = out_file.stat().st_size / (1024**2)
        print(f"Successfully bundled ensemble checkpoints -> {out_file} ({size_mb:.2f} MB)")
        if not args.demo:
            return

    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    submission = load_submission(
        checkpoints=args.checkpoints,
        device=device,
        allow_random_init=args.allow_random_init,
    )

    if not args.demo and args.bids_dir is None and args.vhdr is None and not args.synthetic:
        n_params = sum(p.numel() for p in submission.parameters())
        print(
            f"SleepOnsetSubmission ready | {submission.n_models} models | "
            f"aux_dim={submission.aux_dim} | total params: {n_params:,} | device: {device}"
        )
        print("Tip: pass --demo --bids_dir <nm000287_dir> or --demo --synthetic to run simulation.")
        return

    if args.synthetic:
        x_uv, n2_onset, rec_id = _generate_synthetic_recording(
            n2_onset_s=args.n2_onset or 450.0
        )
    elif args.vhdr is not None:
        x_uv, n2_onset, rec_id = _load_vhdr_recording(args.vhdr, n2_onset=args.n2_onset)
    else:
        bids_dir = args.bids_dir or Path(Config.LOCAL_DATA_DIR)
        x_uv, n2_onset, rec_id, split = _load_bids_recording_for_demo(bids_dir, rec_id=args.rec_id)
        print(f"Selected recording {rec_id} (split={split}) from {bids_dir}")

    out_plot = None if args.no_plot else (args.out_plot or Path("reports") / f"demo_countdown_{rec_id}.png")
    run_demo(
        submission=submission,
        x_uv=x_uv,
        rec_id=rec_id,
        n2_onset=n2_onset,
        trim_start_s=args.trim_start_s,
        delay_s=args.delay,
        print_step=args.step,
        out_plot=out_plot,
    )


if __name__ == "__main__":
    main()
