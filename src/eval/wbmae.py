import numpy as np
import torch
from scipy.stats import pearsonr

from configs import Config


def compute_recording_wbmae(y_true, y_pred, bins=Config.BINS, weights=Config.BIN_WEIGHTS):
    """Tính W-bMAE (trọng số 10/5/3/1) cho 1 bản ghi."""
    y_true = np.asarray(y_true, dtype=np.float64)
    y_pred = np.clip(np.asarray(y_pred, dtype=np.float64), 0.0, Config.TARGET_CAP_SEC)

    weighted_sum = 0.0
    total_weight = 0.0

    for idx, ((lo, hi), w) in enumerate(zip(bins, weights, strict=True)):
        mask = (y_true >= lo) & (y_true <= hi) if idx == len(bins) - 1 else (y_true >= lo) & (y_true < hi)
        if np.any(mask):
            mae_bin = np.mean(np.abs(y_pred[mask] - y_true[mask]))
            weighted_sum += w * mae_bin
            total_weight += w

    return weighted_sum / total_weight if total_weight > 0 else np.nan


def compute_dataset_wbmae(y_true_dict, y_pred_dict, weights=Config.BIN_WEIGHTS):
    """Trung bình đều W-bMAE trên tất cả các bản ghi."""
    scores = [
        compute_recording_wbmae(y_true_dict[rid], y_pred_dict[rid], weights=weights)
        for rid in y_true_dict
    ]
    return float(np.nanmean(scores)), scores


def compute_full_scores(
    y_true_dict,
    y_pred_dict,
    brain_model_name="baseline",
    model_variant="Median",
    loss_name="{'name': 'None'}",
    n_total_params=0,
    n_trainable_params=0,
    training_time_s=0.0,
    peak_gpu_memory_mb=np.nan,
    peak_cpu_memory_mb=0.0,
    seed=Config.SEED,
    eval_mode="5fold_group_cv",
):
    """
    Tính đủ 21 cột giống hệt file debug_unfreeze_scores.csv + thêm cột test/wbmae (trọng số 10/5/3/1).
    """
    # Gộp toàn bộ window để tính các chỉ số pooled (MSE, RMSE, MAE, Pearson, R2, NRMSE)
    y_true_all = np.concatenate([np.asarray(y_true_dict[rid], dtype=np.float64) for rid in y_true_dict])
    y_pred_all = np.concatenate([
        np.clip(np.asarray(y_pred_dict[rid], dtype=np.float64), 0.0, Config.TARGET_CAP_SEC)
        for rid in y_true_dict
    ])

    mse = float(np.mean((y_pred_all - y_true_all) ** 2))
    rmse = float(np.sqrt(mse))
    mae = float(np.mean(np.abs(y_pred_all - y_true_all)))

    # Pearson r (nếu dự đoán là hằng số như Median thì trả về NaN thay vì báo lỗi)
    if np.std(y_pred_all) > 1e-12 and np.std(y_true_all) > 1e-12:
        r_val = float(pearsonr(y_true_all, y_pred_all)[0])
    else:
        r_val = np.nan

    var_true = float(np.var(y_true_all))
    r2 = float(1.0 - mse / var_true) if var_true > 1e-12 else np.nan
    nrmse = float(rmse / np.sqrt(var_true)) if var_true > 1e-12 else np.nan

    # bMAE không trọng số (weights=[1,1,1,1]) và W-bMAE có trọng số chuẩn (10/5/3/1)
    bmae_unweighted, _ = compute_dataset_wbmae(y_true_dict, y_pred_dict, weights=[1.0, 1.0, 1.0, 1.0])
    wbmae_weighted, _ = compute_dataset_wbmae(y_true_dict, y_pred_dict, weights=Config.BIN_WEIGHTS)

    return {
        "test/loss": mse / 1e4,            # Cùng tỷ lệ thang đo với cột test/loss trong file mẫu
        "test/loss_mse": mse,
        "test/rmse": rmse,
        "test/mae": mae,
        "test/pearsonr": r_val,
        "test/r2_score": r2,
        "test/normalized_rmse": nrmse,
        "test/bmae": bmae_unweighted,
        "test/wbmae": wbmae_weighted,      # Chỉ số chấm điểm chính thức của Track 03 (10/5/3/1)
        "n_total_params": int(n_total_params),
        "n_trainable_params": int(n_trainable_params),
        "training_time_s": float(training_time_s),
        "peak_gpu_memory_mb": peak_gpu_memory_mb,
        "peak_cpu_memory_mb": float(peak_cpu_memory_mb),
        "task_name": "sleep_onset",
        "dataset_name": "Interaxon2026Muse",
        "space_name": np.nan,
        "brain_model_name": brain_model_name,
        "model_variant": model_variant,
        "loss": loss_name,
        "seed": int(seed),
        "eval_mode": eval_mode,
    }


def weighted_l1_loss(preds, targets):
    """Hàm Loss Weighted L1 bám sát trọng số 10/5/3/1 của W-bMAE cho nhóm Deep Learning."""
    weights = torch.ones_like(targets)
    weights = torch.where((targets >= 90.0) & (targets < 300.0), torch.tensor(3.0, device=targets.device), weights)
    weights = torch.where((targets >= 40.0) & (targets < 90.0), torch.tensor(5.0, device=targets.device), weights)
    weights = torch.where((targets >= 0.0) & (targets < 40.0), torch.tensor(10.0, device=targets.device), weights)
    return torch.mean(weights * torch.abs(preds - targets))