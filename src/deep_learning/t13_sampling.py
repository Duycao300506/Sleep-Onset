from __future__ import annotations

import numpy as np
import torch
from torch.utils.data import WeightedRandomSampler

from configs import Config

BIN_EDGES = np.array([0.0, 40.0, 90.0, 300.0, 600.0])
BIN_WEIGHTS = np.asarray(Config.BIN_WEIGHTS, dtype=np.float64)


def compute_sample_weights(y_sec: np.ndarray | torch.Tensor) -> torch.Tensor:
    """Tính trọng số cho từng cửa sổ dựa trên khoảng cách thời gian tới N2 (giây)."""
    if isinstance(y_sec, torch.Tensor):
        y_np = y_sec.detach().cpu().numpy()
    else:
        y_np = y_sec

    # Phân loại các giá trị y vào các bin theo Config.BIN_WEIGHTS
    b = np.digitize(y_np, BIN_EDGES[1:-1], right=False)
    
    # Gán trọng số tương ứng từ bảng trọng số chuẩn
    weights = np.zeros_like(y_np, dtype=np.float64)
    for i, bin_idx in enumerate(b):
        if bin_idx < len(BIN_WEIGHTS):
            weights[i] = BIN_WEIGHTS[bin_idx]
        else:
            weights[i] = BIN_WEIGHTS[-1]

    return torch.tensor(weights, dtype=torch.float32)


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


def build_weighted_sampler(y_train: np.ndarray | torch.Tensor, num_samples: int | None = None) -> WeightedRandomSampler:
    """Tạo WeightedRandomSampler ưu tiên các mẫu có trọng số W-bMAE cao."""
    weights = compute_sample_weights(y_train)
    if num_samples is None:
        num_samples = len(weights)
    
    # Đảm bảo trọng số dương và không chứa NaN/Inf
    weights = torch.nan_to_num(weights, nan=1.0, positiveinf=1.0, negativeinf=1.0)
    weights = torch.clamp(weights, min=1e-6)

    return WeightedRandomSampler(
        weights=weights,
        num_samples=num_samples,
        replacement=True,
    )
