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
