import torch
from torch.utils.data import WeightedRandomSampler


def compute_sample_weights(y_sec: torch.Tensor) -> torch.Tensor:
    """Trọng số 10 / 5 / 3 / 1 theo thời gian còn lại tới N2 (giây)."""
    weights = torch.ones_like(y_sec, dtype=torch.float32)
    weights = torch.where(y_sec <= 360.0, torch.full_like(weights, 3.0), weights)
    weights = torch.where(y_sec <= 180.0, torch.full_like(weights, 5.0), weights)
    weights = torch.where(y_sec <= 60.0, torch.full_like(weights, 10.0), weights)
    return weights


def weighted_l1_loss(
    preds: torch.Tensor,
    targets: torch.Tensor,
    weights: torch.Tensor,
    mask: torch.Tensor | None = None,
) -> torch.Tensor:
    """Weighted L1 Loss = trung bình của w_t * |y_hat_t - y_t|."""
    abs_err = torch.abs(preds - targets) * weights
    if mask is not None:
        mask_f = mask.float()
        return (abs_err * mask_f).sum() / mask_f.sum().clamp_min(1.0)
    return abs_err.mean()


def build_weighted_sampler(
    sample_weights: torch.Tensor,
    num_samples: int | None = None,
) -> WeightedRandomSampler:
    """Tạo WeightedRandomSampler ưu tiên các mẫu có trọng số cao."""
    if num_samples is None:
        num_samples = len(sample_weights)
    return WeightedRandomSampler(
        weights=sample_weights.double(),
        num_samples=num_samples,
        replacement=True,
    )