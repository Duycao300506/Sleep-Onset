import torch
from torch.utils.data import WeightedRandomSampler
from configs import Config

def compute_sample_weights(y_sec: torch.Tensor, bins=None, weights=None) -> torch.Tensor:
    """
    Tính toán trọng số mẫu dựa trên khoảng cách tới thời điểm sleep onset,
    sử dụng đồng bộ các mốc BINS từ Config (mặc định [40, 90, 300]) và PyTorch tensor.
    """
    if bins is None:
        bins = getattr(Config, "BINS", [40, 90, 300])
    
    if weights is None:
        # Trọng số tương ứng: [10.0, 5.0, 3.0, 1.0] tương ứng vùng sát mốc nhất đến xa nhất
        weights = [10.0, 5.0, 3.0, 1.0]
        
    weights_tensor = torch.ones_like(y_sec, dtype=torch.float32)
    abs_y = torch.abs(y_sec)
    
    # Gán trọng số theo các mốc bins từ Config
    # Khoảng < bins[0]
    weights_tensor = torch.where(abs_y < bins[0], torch.full_like(weights_tensor, weights[0]), weights_tensor)
    
    # Các khoảng giữa bins[i] và bins[i+1]
    for i in range(len(bins) - 1):
        mask = (abs_y >= bins[i]) & (abs_y < bins[i+1])
        weights_tensor = torch.where(mask, torch.full_like(weights_tensor, weights[i+1]), weights_tensor)
        
    # Khoảng >= bins[-1]
    mask_last = abs_y >= bins[-1]
    weights_tensor = torch.where(mask_last, torch.full_like(weights_tensor, weights[-1]), weights_tensor)
    
    return weights_tensor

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
