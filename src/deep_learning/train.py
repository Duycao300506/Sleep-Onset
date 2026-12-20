"""Script huấn luyện mô hình T12 (CNN + Causal GRU) cho dự án Sleep Onset Prediction.

Cải tiến ổn định 5-fold (chống sập về hằng số ~62s):
    - Truyền `mask` vào `CNNCausalGRU` để `BatchNorm1d` chỉ học trên cửa sổ thật (không pad 0).
    - Dùng Weighted Smooth L1 Loss (`beta=5.0s`) bám sát W-bMAE nhưng mượt gradient quanh cực tiểu.
    - Truyền đặc trưng phụ trợ hoàn toàn nhân quả (`elapsed / 600` và cờ QC `bad`, tắt bằng `--no_aux`).
    - Cố định seed theo từng fold, LR warmup + CosineAnnealingLR, Early Stopping.
    - Đánh giá thêm 40 bản ghi `official_test_seen` và xuất đủ 24 cột chuẩn `compute_full_scores`.

Sử dụng:
    python -m src.deep_learning.train --processed_dir data/processed --epochs 25 --batch_size 8 --save_dir checkpoints
"""

from __future__ import annotations

import argparse
import math
import random
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from configs import Config
from src.data.dataset import SleepSequenceDataset, WindowStore, collate_sequences
from src.deep_learning.t12_cnn_gru import CNNCausalGRU
from src.deep_learning.t13_sampling import (
    build_record_sampler,
    compute_sample_weights,
    record_sampling_weights,
)
from src.eval.cv import get_folds_from_column
from src.eval.wbmae import compute_dataset_wbmae, compute_full_scores


def set_seed(seed: int) -> None:
    """Cố định seed cho Python và PyTorch (Dataset đã dùng `np.random.default_rng(seed)`)."""
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def build_aux_tensor(batch: dict, device: torch.device) -> torch.Tensor:
    """Tạo tensor đặc trưng phụ trợ nhân quả (B, L, 2): [elapsed_s / 600, bad_flag]."""
    elapsed_norm = (batch["elapsed"].to(device) / float(Config.TARGET_CAP_SEC)).clamp(0.0, 2.5)
    bad_flag = batch["bad"].to(device).float()
    return torch.stack([elapsed_norm, bad_flag], dim=-1)


def build_point_weights(
    batch: dict, device: torch.device, weight_mode: str = "metric"
) -> torch.Tensor:
    """Trọng số từng cửa sổ (B, L). Mọi chế độ đều chuẩn hoá tổng = 1 trên mỗi bản ghi.

    - ``metric``: trọng số W-bMAE chính thức do Dataset tính (mỗi bin có mặt được cân bằng).
    - ``fixed``:  trọng số cố định 10/5/3/1 theo bin của từng cửa sổ (T13 theo đề bài).
    - ``none``:   L1 không trọng số (mốc đối chứng cho ablation).
    """
    if weight_mode == "metric":
        return batch["w"].to(device)
    mask_f = batch["mask"].to(device).float()
    if weight_mode == "none":
        base = mask_f
    elif weight_mode == "fixed":
        base = compute_sample_weights(batch["y"].to(device)) * mask_f
    else:
        raise ValueError(f"weight_mode không hợp lệ: {weight_mode!r}")
    return base / base.sum(dim=1, keepdim=True).clamp(min=1e-8)


def train_one_epoch(
    model: CNNCausalGRU,
    dataloader: DataLoader,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
    use_aux: bool = True,
    smooth_beta: float = 5.0,
    grad_clip: float = Config.GRAD_CLIP,
    chunk_size: int = 512,
    weight_mode: str = "metric",
) -> float:
    """Huấn luyện 1 epoch, trả về loss trung bình theo số bản ghi (sequence)."""
    model.train()
    total_loss = 0.0
    total_records = 0

    for batch in dataloader:
        x = batch["x"].to(device)
        y = batch["y"].to(device)
        w = build_point_weights(batch, device, weight_mode)
        mask = batch["mask"].to(device)
        aux = build_aux_tensor(batch, device) if use_aux else None

        optimizer.zero_grad()

        # Truyền `mask` để CNN/BatchNorm chỉ tính trên cửa sổ thật (không dính padding 0)
        preds = model(x, mask=mask, aux=aux, clamp_output=False, chunk_size=chunk_size)

        n_records = x.size(0)
        if smooth_beta > 0.0:
            point_err = F.smooth_l1_loss(preds, y, reduction="none", beta=smooth_beta)
        else:
            point_err = (preds - y).abs()

        loss = (w * point_err * mask.float()).sum() / n_records

        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=grad_clip)
        optimizer.step()

        total_loss += loss.item() * n_records
        total_records += n_records

    return total_loss / max(total_records, 1)


@torch.no_grad()
def predict_dataset(
    model: CNNCausalGRU,
    dataloader: DataLoader,
    device: torch.device,
    use_aux: bool = True,
    chunk_size: int = 512,
) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray]]:
    """Chạy suy luận trên toàn bộ dataloader và gom kết quả theo `rec_id`."""
    model.eval()
    y_true_dict: dict[str, np.ndarray] = {}
    y_pred_dict: dict[str, np.ndarray] = {}

    for batch in dataloader:
        x = batch["x"].to(device)
        y = batch["y"]
        mask = batch["mask"]
        rec_ids = batch["rec_id"]
        aux = build_aux_tensor(batch, device) if use_aux else None

        preds = model.predict(
            x,
            mask=mask.to(device),
            aux=aux,
            chunk_size=chunk_size,
        ).cpu()

        for i in range(len(preds)):
            rid = rec_ids[i]
            valid_len = int(mask[i].sum().item())
            if valid_len > 0:
                p_arr = np.clip(
                    preds[i, :valid_len].numpy().astype(np.float64),
                    0.0,
                    Config.TARGET_CAP_SEC,
                )
                t_arr = y[i, :valid_len].numpy().astype(np.float64)
                y_pred_dict[rid] = p_arr
                y_true_dict[rid] = t_arr

    return y_true_dict, y_pred_dict


@torch.no_grad()
def evaluate(
    model: CNNCausalGRU,
    dataloader: DataLoader,
    device: torch.device,
    use_aux: bool = True,
    chunk_size: int = 512,
) -> tuple[float, dict[str, np.ndarray], dict[str, np.ndarray]]:
    """Đánh giá W-bMAE chính thức theo từng rec_id và trả về dict nhãn/dự đoán."""
    y_true_dict, y_pred_dict = predict_dataset(
        model, dataloader, device, use_aux=use_aux, chunk_size=chunk_size
    )
    mean_score, _ = compute_dataset_wbmae(y_true_dict, y_pred_dict)
    return mean_score, y_true_dict, y_pred_dict


def _make_warmup_cosine_scheduler(
    optimizer: torch.optim.Optimizer,
    total_epochs: int,
    warmup_epochs: int = 2,
    min_lr_ratio: float = 0.05,
) -> torch.optim.lr_scheduler.LambdaLR:
    """Warmup tuyến tính những epoch đầu rồi giảm theo cosine để tránh sốc gradient ở GRU."""
    warmup = max(0, min(warmup_epochs, max(total_epochs - 1, 0)))

    def lr_lambda(epoch_idx: int) -> float:
        if warmup > 0 and epoch_idx < warmup:
            return float(epoch_idx + 1) / float(warmup)
        denom = max(total_epochs - warmup, 1)
        progress = min(max(epoch_idx - warmup, 0) / float(denom), 1.0)
        cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
        return min_lr_ratio + (1.0 - min_lr_ratio) * cosine

    return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=lr_lambda)


def main() -> None:
    parser = argparse.ArgumentParser(description="Huấn luyện mô hình T12 CNN + Causal GRU")
    parser.add_argument("--processed_dir", type=str, default=Config.PROCESSED_DIR)
    parser.add_argument("--save_dir", type=str, default="checkpoints")
    parser.add_argument("--out_dir", type=str, default="reports")
    parser.add_argument("--batch_size", type=int, default=8)
    parser.add_argument("--epochs", type=int, default=25)
    parser.add_argument("--lr", type=float, default=5e-4)
    parser.add_argument("--d_model", type=int, default=128)
    parser.add_argument("--gru_hidden", type=int, default=128)
    parser.add_argument("--gru_layers", type=int, default=1)
    parser.add_argument("--dropout", type=float, default=0.2)
    parser.add_argument("--smooth_beta", type=float, default=5.0)
    parser.add_argument(
        "--loss",
        choices=["smooth_l1", "l1"],
        default="smooth_l1",
        help="l1 = Weighted L1 thuần (đặt smooth_beta=0); smooth_l1 = Smooth L1 (beta=--smooth_beta).",
    )
    parser.add_argument(
        "--weight_mode",
        choices=["metric", "fixed", "none"],
        default="metric",
        help="metric: trọng số W-bMAE chính thức; fixed: 10/5/3/1 theo bin; none: không trọng số.",
    )
    parser.add_argument(
        "--sampler",
        choices=["none", "record"],
        default="none",
        help="record: WeightedRandomSampler theo bản ghi (trọng số 10/5/3/1 trung bình).",
    )
    parser.add_argument("--sampler_power", type=float, default=1.0)
    parser.add_argument(
        "--max_len", type=int, default=240, help="Số cửa sổ cuối giữ lại khi train."
    )
    parser.add_argument(
        "--tag", type=str, default="", help="Hậu tố tên file để không ghi đè kết quả."
    )
    parser.add_argument("--warmup_epochs", type=int, default=2)
    parser.add_argument("--patience", type=int, default=7)
    parser.add_argument("--chunk_size", type=int, default=512)
    parser.add_argument("--num_workers", type=int, default=0)
    parser.add_argument("--seed", type=int, default=Config.SEED)
    parser.add_argument(
        "--no_aux",
        action="store_true",
        help="Chỉ dùng sóng EEG thô (không nối thêm đặc trưng phụ trợ elapsed & cờ QC bad).",
    )
    args = parser.parse_args()

    if args.loss == "l1":
        args.smooth_beta = 0.0
    use_aux = not args.no_aux
    aux_dim = 2 if use_aux else 0
    variant_name = "T12_CNNCausalGRU_aux" if use_aux else "T12_CNNCausalGRU_EEG_only"
    if args.tag:
        variant_name = f"{variant_name}__{args.tag}"
    prefix = f"t12_{args.tag}" if args.tag else "t12"
    loss_name = (
        f"{{'name': 'WbMAE_{args.loss}', 'beta': {args.smooth_beta}, "
        f"'weights': '{args.weight_mode}', 'sampler': '{args.sampler}'}}"
    )

    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"=== Training {variant_name} on device: {device} ===")

    processed_dir = Path(args.processed_dir)
    save_dir = Path(args.save_dir)
    out_dir = Path(args.out_dir)
    save_dir.mkdir(parents=True, exist_ok=True)
    out_dir.mkdir(parents=True, exist_ok=True)

    labels_df = pd.read_csv(processed_dir / "labels.csv")
    if "fold" not in labels_df.columns:
        raise ValueError("labels.csv chưa có cột 'fold'. Hãy chắc chắn đã chạy export.py trước!")
    if "split" not in labels_df.columns:
        raise ValueError("labels.csv chưa có cột 'split'. Hãy chạy lại export.py!")

    train_df = labels_df[labels_df["split"] == "train"].reset_index(drop=True)
    test_df = labels_df[labels_df["split"] == "test"].reset_index(drop=True)
    if train_df.empty:
        raise ValueError("Không có bản ghi nào có split == 'train' trong labels.csv.")

    train_df["fold"] = train_df["fold"].astype(int)
    _ = get_folds_from_column(train_df, fold_col="fold", group_col="participant_id", verify=True)
    folds = sorted(train_df["fold"].unique().tolist())
    print(
        f"Total recordings: {len(labels_df)} | Train CV: {len(train_df)} ({len(folds)} folds) | "
        f"Official Test: {len(test_df)}"
    )

    all_rec_ids = labels_df["rec_id"].tolist()
    print(f"Loading WindowStore for {len(all_rec_ids)} recordings...")
    store = WindowStore(processed_dir, all_rec_ids, preload=True)

    oof_true: dict[str, np.ndarray] = {}
    oof_pred: dict[str, np.ndarray] = {}
    fold_rows: list[dict] = []
    fold_scores: list[float] = []
    best_ckpts: list[Path] = []
    total_params = 0
    trainable_params = 0
    t_cv_start = time.perf_counter()

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    for fold in folds:
        print(f"\n--- START FOLD {fold} / {folds[-1]} ---")
        set_seed(args.seed + fold)

        train_ids = train_df[train_df["fold"] != fold]["rec_id"].tolist()
        val_ids = train_df[train_df["fold"] == fold]["rec_id"].tolist()

        train_ds = SleepSequenceDataset(
            processed_dir,
            train_ids,
            train=True,
            store=store,
            seed=args.seed + fold,
            max_len=args.max_len,
        )
        val_ds = SleepSequenceDataset(
            processed_dir, val_ids, train=False, store=store, seed=args.seed + fold
        )

        if args.sampler == "record":
            n2_by_rec = train_df.set_index("rec_id")["n2_onset"]
            rec_w = record_sampling_weights(
                n2_by_rec.loc[train_ds.rec_ids].to_numpy(),
                max_len=args.max_len,
                power=args.sampler_power,
            )
            sampler = build_record_sampler(rec_w, seed=args.seed + fold)
        else:
            sampler = None
        train_loader = DataLoader(
            train_ds,
            batch_size=args.batch_size,
            shuffle=sampler is None,
            sampler=sampler,
            collate_fn=collate_sequences,
            num_workers=args.num_workers,
        )
        val_loader = DataLoader(
            val_ds,
            batch_size=args.batch_size,
            shuffle=False,
            collate_fn=collate_sequences,
            num_workers=args.num_workers,
        )

        model = CNNCausalGRU(
            in_channels=Config.IN_CHANNELS,
            d_model=args.d_model,
            gru_hidden=args.gru_hidden,
            gru_layers=args.gru_layers,
            dropout=args.dropout,
            aux_dim=aux_dim,
        ).to(device)
        total_params = sum(p.numel() for p in model.parameters())
        trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)

        optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
        scheduler = _make_warmup_cosine_scheduler(
            optimizer, total_epochs=args.epochs, warmup_epochs=args.warmup_epochs
        )

        best_val_wbmae = float("inf")
        no_improve = 0
        best_model_path = save_dir / f"{prefix}_fold{fold}_best.pt"
        t_fold = time.perf_counter()

        for epoch in range(1, args.epochs + 1):
            train_loss = train_one_epoch(
                model,
                train_loader,
                optimizer,
                device,
                use_aux=use_aux,
                smooth_beta=args.smooth_beta,
                grad_clip=Config.GRAD_CLIP,
                chunk_size=args.chunk_size,
                weight_mode=args.weight_mode,
            )
            val_wbmae, _, _ = evaluate(
                model, val_loader, device, use_aux=use_aux, chunk_size=args.chunk_size
            )
            cur_lr = optimizer.param_groups[0]["lr"]
            scheduler.step()

            print(
                f"Epoch {epoch:02d}/{args.epochs:02d} | "
                f"LR: {cur_lr:.2e} | "
                f"Train Loss: {train_loss:.4f} | "
                f"Val W-bMAE: {val_wbmae:.2f}"
            )

            if val_wbmae < best_val_wbmae - 1e-4:
                best_val_wbmae = val_wbmae
                no_improve = 0
                torch.save(model.state_dict(), best_model_path)
            else:
                no_improve += 1
                if args.patience > 0 and no_improve >= args.patience:
                    print(f"Early stopping at epoch {epoch} (no improvement for {no_improve} epochs).")
                    break

        fold_time_s = time.perf_counter() - t_fold
        model.load_state_dict(torch.load(best_model_path, map_location=device, weights_only=True))
        best_score, yt_fold, yp_fold = evaluate(
            model, val_loader, device, use_aux=use_aux, chunk_size=args.chunk_size
        )

        peak_gpu_mb = (
            float(torch.cuda.max_memory_allocated(device) / (1024**2))
            if device.type == "cuda"
            else np.nan
        )
        fold_detail = compute_full_scores(
            yt_fold,
            yp_fold,
            brain_model_name="dl_t12_cnn_gru",
            model_variant=variant_name,
            loss_name=loss_name,
            n_total_params=total_params,
            n_trainable_params=trainable_params,
            training_time_s=fold_time_s,
            peak_gpu_memory_mb=peak_gpu_mb,
            seed=args.seed + fold,
            eval_mode="5fold_group_cv_unseen",
        )
        fold_detail["fold"] = fold
        fold_rows.append(fold_detail)
        fold_scores.append(best_score)
        best_ckpts.append(best_model_path)

        oof_true.update(yt_fold)
        oof_pred.update(yp_fold)
        print(f"--> Fold {fold} complete. Best Val W-bMAE: {best_score:.2f}")

    total_cv_time_s = time.perf_counter() - t_cv_start
    peak_gpu_mb = (
        float(torch.cuda.max_memory_allocated(device) / (1024**2))
        if device.type == "cuda"
        else np.nan
    )

    score_rows: list[dict] = []
    row_unseen = compute_full_scores(
        oof_true,
        oof_pred,
        brain_model_name="dl_t12_cnn_gru",
        model_variant=variant_name,
        loss_name=loss_name,
        n_total_params=total_params,
        n_trainable_params=trainable_params,
        training_time_s=total_cv_time_s,
        peak_gpu_memory_mb=peak_gpu_mb,
        seed=args.seed,
        eval_mode="5fold_group_cv_unseen",
    )
    row_unseen["fold_wbmae_mean"] = float(np.mean(fold_scores))
    row_unseen["fold_wbmae_std"] = (
        float(np.std(fold_scores, ddof=1)) if len(fold_scores) > 1 else 0.0
    )
    score_rows.append(row_unseen)

    # Đánh giá trên 40 bản ghi test chính thức (trung bình dự đoán 5 fold)
    if not test_df.empty:
        test_ds = SleepSequenceDataset(
            processed_dir, test_df["rec_id"].tolist(), train=False, store=store, seed=args.seed
        )
        test_loader = DataLoader(
            test_ds,
            batch_size=args.batch_size,
            shuffle=False,
            collate_fn=collate_sequences,
            num_workers=args.num_workers,
        )
        test_true: dict[str, np.ndarray] = {}
        test_preds_per_fold: dict[str, list[np.ndarray]] = {}

        model = CNNCausalGRU(
            in_channels=Config.IN_CHANNELS,
            d_model=args.d_model,
            gru_hidden=args.gru_hidden,
            gru_layers=args.gru_layers,
            dropout=args.dropout,
            aux_dim=aux_dim,
        ).to(device)
        for ckpt_path in best_ckpts:
            model.load_state_dict(torch.load(ckpt_path, map_location=device, weights_only=True))
            yt_test, yp_test = predict_dataset(
                model, test_loader, device, use_aux=use_aux, chunk_size=args.chunk_size
            )
            test_true = yt_test
            for rid, pred_arr in yp_test.items():
                test_preds_per_fold.setdefault(rid, []).append(pred_arr)

        test_pred_ens = {
            rid: np.clip(np.mean(arrs, axis=0), 0.0, Config.TARGET_CAP_SEC)
            for rid, arrs in test_preds_per_fold.items()
        }
        row_seen = compute_full_scores(
            test_true,
            test_pred_ens,
            brain_model_name="dl_t12_cnn_gru",
            model_variant=variant_name,
            loss_name=loss_name,
            n_total_params=total_params,
            n_trainable_params=trainable_params,
            training_time_s=total_cv_time_s,
            peak_gpu_memory_mb=peak_gpu_mb,
            seed=args.seed,
            eval_mode="official_test_seen",
        )
        row_seen["fold_wbmae_mean"] = row_seen["test/wbmae"]
        row_seen["fold_wbmae_std"] = 0.0
        score_rows.append(row_seen)

    # Lưu bảng điểm 24 cột, chi tiết từng fold và dự đoán OOF
    scores_df = pd.DataFrame(score_rows)
    folds_df = pd.DataFrame(fold_rows)
    oof_records = []
    for rid in train_df["rec_id"].tolist():
        if rid not in oof_true:
            continue
        yt = oof_true[rid]
        yp = oof_pred[rid]
        for w_idx, (y_val, p_val) in enumerate(zip(yt, yp, strict=True)):
            oof_records.append(
                {
                    "rec_id": rid,
                    "window_idx": w_idx,
                    "elapsed_time": float((w_idx + 1) * Config.WINDOW_SEC),
                    "y": float(y_val),
                    "y_pred": float(p_val),
                }
            )
    oof_df = pd.DataFrame(oof_records)

    stem = f"t12_{args.tag}" if args.tag else "t12_cnn_gru"
    scores_csv = out_dir / f"{stem}_scores.csv"
    folds_csv = out_dir / f"{stem}_folds.csv"
    oof_csv = out_dir / f"{prefix}_oof_predictions.csv"
    scores_df.to_csv(scores_csv, index=False)
    folds_df.to_csv(folds_csv, index=False)
    oof_df.to_csv(oof_csv, index=False)

    cols_show = [
        "model_variant",
        "eval_mode",
        "test/wbmae",
        "fold_wbmae_mean",
        "fold_wbmae_std",
        "test/bmae",
        "test/mae",
        "test/rmse",
    ]
    print("\n========================================")
    print(f"RESULTS: {variant_name} (W-bMAE, lower is better)")
    print("========================================")
    print(scores_df[cols_show].round(2).to_string(index=False))
    print(f"\n-> Summary scores (24 cols) : {scores_csv}")
    print(f"-> 5-fold details           : {folds_csv}")
    print(f"-> OOF predictions          : {oof_csv}")


if __name__ == "__main__":
    main()
