from __future__ import annotations

import numpy as np
import torch
from torch.utils.data import WeightedRandomSampler

from configs import Config

BIN_EDGES = np.array([0.0, 40.0, 90.0, 300.0, 600.0])
BIN_WEIGHTS = np.asarray(Config.BIN_WEIGHTS, dtype=np.float64)


def compute_sample_weights(y_sec: np.ndarray | torch.Tensor) -> torch.Tensor:
    """Tính trọng số mẫu chuẩn hóa, hỗ trợ mọi shape (1D, 2D) và giữ nguyên device."""
    if isinstance(y_sec, torch.Tensor):
        device = y_sec.device
        y_np = y_sec.detach().cpu().numpy()
    else:
        device = None
        y_np = np.asarray(y_sec)

    # Vector hóa phân bin bằng np.digitize và np.clip để tránh dùng vòng lặp thủ công
    b = np.clip(np.digitize(y_np, BIN_EDGES[1:-1], right=False), 0, len(BIN_WEIGHTS) - 1)
    weights = BIN_WEIGHTS[b]

    return torch.as_tensor(weights, dtype=torch.float32, device=device)


def weighted_l1_loss(
    preds: torch.Tensor,
    targets: torch.Tensor,
    weights: torch.Tensor | None = None,
    mask: torch.Tensor | None = None,
) -> torch.Tensor:
    """Weighted L1 Loss = trung bình có trọng số của w * |y_hat - y|."""
    abs_err = (preds - targets).abs()

    if weights is not None:
        abs_err = abs_err * weights

    if mask is not None:
        mask_f = mask.float()
        return (abs_err * mask_f).sum() / mask_f.sum().clamp(min=1.0)

    return abs_err.mean()


def build_weighted_sampler(
    y_train: np.ndarray | torch.Tensor, num_samples: int | None = None
) -> WeightedRandomSampler:
    """Tạo WeightedRandomSampler an toàn, không bị crash."""
    weights = compute_sample_weights(y_train)
    if weights.ndim > 1:
        weights = weights.mean(dim=1)  # Quy đổi về 1 chiều nếu tensor đầu vào dạng 2 chiều (B, L)

    if num_samples is None:
        num_samples = len(weights)

    # Sửa đúng tên tham số PyTorch: posinf và neginf thay vì positiveinf/negativeinf
    weights = torch.nan_to_num(weights, nan=1.0, posinf=1.0, neginf=1.0)
    weights = torch.clamp(weights, min=1e-6, max=1e3)

    return WeightedRandomSampler(
        weights=weights,
        num_samples=num_samples,
        replacement=True,
    )


def record_sampling_weights(
    n2_onsets: np.ndarray | list[float],
    window_sec: float = Config.WINDOW_SEC,
    max_len: int | None = None,
    power: float = 1.0,
) -> np.ndarray:
    """Trọng số lấy mẫu cho từng BẢN GHI (đơn vị train của GRU là cả chuỗi, không phải cửa sổ).

    Với mỗi bản ghi, dựng nhãn y theo đúng công thức của export.py rồi lấy trung bình trọng số
    10/5/3/1 của các cửa sổ (chỉ tính ``max_len`` cửa sổ cuối nếu có, khớp với cách Dataset cắt
    chuỗi lúc train). Bản ghi ngắn / có nhiều cửa sổ gần N2 sẽ nặng hơn và được bốc nhiều hơn.
    ``power`` > 1 làm sự chênh lệch giữa các bản ghi rõ hơn.
    """
    out = []
    for n2 in np.asarray(n2_onsets, dtype=np.float64):
        n_win = int(np.floor(n2 / window_sec + 1e-9))
        if n_win < 1:
            out.append(1.0)
            continue
        y = np.clip(n2 - (np.arange(n_win) + 1) * window_sec, 0.0, Config.TARGET_CAP_SEC)
        if max_len:
            y = y[-max_len:]
        out.append(float(compute_sample_weights(y).mean()))
    return np.power(np.asarray(out, dtype=np.float64), power)


def build_record_sampler(
    record_weights: np.ndarray | list[float],
    num_samples: int | None = None,
    seed: int | None = None,
) -> WeightedRandomSampler:
    """WeightedRandomSampler theo bản ghi (có hoàn lại). Dùng với DataLoader(shuffle=False)."""
    w = torch.as_tensor(np.asarray(record_weights, dtype=np.float64))
    w = torch.nan_to_num(w, nan=1.0, posinf=1.0, neginf=1.0).clamp(min=1e-6)
    gen = None if seed is None else torch.Generator().manual_seed(int(seed))
    return WeightedRandomSampler(
        weights=w, num_samples=num_samples or len(w), replacement=True, generator=gen
    )
