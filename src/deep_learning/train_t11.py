"""Script huấn luyện mô hình T11 (Single-Window 1D-CNN không ngữ cảnh).

Vai trò khoa học (Ablation Study):
    Mốc Deep Learning chỉ nhìn từng cửa sổ EEG 5 giây độc lập (không có Causal GRU),
    dùng chung bộ 5-fold từ `data/processed/labels.csv` để so sánh trực tiếp với
    Baseline T8–T10 và mô hình chuỗi T12–T13.

Cách chạy:
    python -m src.deep_learning.train_t11 --processed_dir data/processed --epochs 20 --batch_size 8 --save_dir checkpoints
"""

from __future__ import annotations

import argparse
import random
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

from configs import Config
from src.data.dataset import SleepSequenceDataset, WindowStore, collate_sequences
from src.deep_learning.t11_cnn import SingleWindowCNN
from src.eval.cv import get_folds_from_column
from src.eval.wbmae import compute_dataset_wbmae, compute_full_scores


def set_seed(seed: int) -> None:
    """Cố định seed cho Python và PyTorch (Dataset đã dùng `np.random.default_rng(seed)`)."""
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _forward_in_chunks(
    model: SingleWindowCNN,
    x_valid: torch.Tensor,
    chunk_size: int = 512,
    use_predict: bool = False,
) -> torch.Tensor:
    """Chạy SingleWindowCNN theo từng cụm cửa sổ nhỏ để tránh tràn VRAM trên GPU nhỏ."""
    n_valid = x_valid.size(0)
    if n_valid <= chunk_size:
        return model.predict(x_valid) if use_predict else model(x_valid)

    parts = []
    for start in range(0, n_valid, chunk_size):
        chunk = x_valid[start : start + chunk_size]
        parts.append(model.predict(chunk) if use_predict else model(chunk))
    return torch.cat(parts, dim=0)


def train_one_epoch(
    model: SingleWindowCNN,
    dataloader: DataLoader,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
    grad_clip: float = Config.GRAD_CLIP,
    chunk_size: int = 512,
) -> float:
    """Huấn luyện 1 epoch chỉ trên các cửa sổ thật (mask == True), tối ưu trực tiếp W-bMAE.

    Chỉ đưa `x[mask]` vào `SingleWindowCNN` để `BatchNorm1d` không bao giờ học trên vùng padding 0.
    """
    model.train()
    total_loss = 0.0
    total_records = 0

    for batch in dataloader:
        x = batch["x"].to(device)
        y = batch["y"].to(device)
        w = batch["w"].to(device)
        mask = batch["mask"].to(device)

        n_records = x.size(0)
        x_valid = x[mask]
        y_valid = y[mask]
        w_valid = w[mask]
        if x_valid.numel() == 0:
            continue

        optimizer.zero_grad()
        preds = _forward_in_chunks(model, x_valid, chunk_size=chunk_size, use_predict=False)
        loss = (w_valid * (preds - y_valid).abs()).sum() / n_records

        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=grad_clip)
        optimizer.step()

        total_loss += loss.item() * n_records
        total_records += n_records

    return total_loss / max(total_records, 1)


@torch.no_grad()
def predict_dataset(
    model: SingleWindowCNN,
    dataloader: DataLoader,
    device: torch.device,
    chunk_size: int = 512,
) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray]]:
    """Dự đoán toàn bộ tập dữ liệu và gom theo từng `rec_id`."""
    model.eval()
    y_true_dict: dict[str, np.ndarray] = {}
    y_pred_dict: dict[str, np.ndarray] = {}

    for batch in dataloader:
        x = batch["x"].to(device)
        y = batch["y"]
        mask = batch["mask"]
        rec_ids = batch["rec_id"]

        lengths = mask.sum(dim=1).tolist()
        x_valid = x[mask.to(device)]
        if x_valid.numel() == 0:
            continue

        preds_valid = (
            _forward_in_chunks(model, x_valid, chunk_size=chunk_size, use_predict=True)
            .cpu()
            .numpy()
            .astype(np.float64)
        )

        offset = 0
        for i, valid_len in enumerate(lengths):
            if valid_len <= 0:
                continue
            rid = rec_ids[i]
            p_arr = np.clip(preds_valid[offset : offset + valid_len], 0.0, Config.TARGET_CAP_SEC)
            t_arr = y[i, :valid_len].numpy().astype(np.float64)
            y_pred_dict[rid] = p_arr
            y_true_dict[rid] = t_arr
            offset += valid_len

    return y_true_dict, y_pred_dict


@torch.no_grad()
def evaluate(
    model: SingleWindowCNN,
    dataloader: DataLoader,
    device: torch.device,
    chunk_size: int = 512,
) -> tuple[float, dict[str, np.ndarray], dict[str, np.ndarray]]:
    """Tính W-bMAE chính thức và trả về dict nhãn thật / dự đoán."""
    y_true_dict, y_pred_dict = predict_dataset(model, dataloader, device, chunk_size=chunk_size)
    mean_score, _ = compute_dataset_wbmae(y_true_dict, y_pred_dict)
    return mean_score, y_true_dict, y_pred_dict


def main() -> None:
    parser = argparse.ArgumentParser(description="Huấn luyện mô hình T11 Single-Window 1D-CNN")
    parser.add_argument("--processed_dir", type=str, default=Config.PROCESSED_DIR)
    parser.add_argument("--save_dir", type=str, default="checkpoints")
    parser.add_argument("--out_dir", type=str, default="reports")
    parser.add_argument("--batch_size", type=int, default=8)
    parser.add_argument("--epochs", type=int, default=Config.EPOCHS)
    parser.add_argument("--lr", type=float, default=Config.LEARNING_RATE)
    parser.add_argument("--d_model", type=int, default=128)
    parser.add_argument("--dropout", type=float, default=0.2)
    parser.add_argument("--patience", type=int, default=Config.EARLY_STOP_PATIENCE)
    parser.add_argument("--chunk_size", type=int, default=512)
    parser.add_argument("--num_workers", type=int, default=0)
    parser.add_argument("--seed", type=int, default=Config.SEED)
    args = parser.parse_args()

    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"=== Training T11 (Single-Window 1D-CNN) on device: {device} ===")

    processed_dir = Path(args.processed_dir)
    save_dir = Path(args.save_dir)
    out_dir = Path(args.out_dir)
    save_dir.mkdir(parents=True, exist_ok=True)
    out_dir.mkdir(parents=True, exist_ok=True)

    labels_df = pd.read_csv(processed_dir / "labels.csv")
    if "fold" not in labels_df.columns:
        raise ValueError("labels.csv chưa có cột 'fold'. Hãy chạy src.data.export trước!")
    if "split" not in labels_df.columns:
        raise ValueError("labels.csv chưa có cột 'split'. Hãy chạy lại src.data.export!")

    train_df = labels_df[labels_df["split"] == "train"].reset_index(drop=True)
    test_df = labels_df[labels_df["split"] == "test"].reset_index(drop=True)
    if train_df.empty:
        raise ValueError("Không có bản ghi nào có split == 'train' trong labels.csv.")

    train_df["fold"] = train_df["fold"].astype(int)
    # Kiểm tra chắc chắn không rò rỉ participant_id giữa các fold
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
    fold_wbmaes: list[float] = []
    best_ckpts: list[Path] = []
    total_params = 0
    trainable_params = 0
    t_cv_start = time.perf_counter()

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    for fold in folds:
        print(f"\n--- T11 FOLD {fold} / {folds[-1]} ---")
        set_seed(args.seed + fold)

        train_ids = train_df[train_df["fold"] != fold]["rec_id"].tolist()
        val_ids = train_df[train_df["fold"] == fold]["rec_id"].tolist()

        train_ds = SleepSequenceDataset(
            processed_dir, train_ids, train=True, store=store, seed=args.seed + fold
        )
        val_ds = SleepSequenceDataset(
            processed_dir, val_ids, train=False, store=store, seed=args.seed + fold
        )

        train_loader = DataLoader(
            train_ds,
            batch_size=args.batch_size,
            shuffle=True,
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

        model = SingleWindowCNN(
            in_channels=Config.IN_CHANNELS,
            d_model=args.d_model,
            dropout=args.dropout,
        ).to(device)
        total_params = sum(p.numel() for p in model.parameters())
        trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)

        optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer, mode="min", factor=0.5, patience=2
        )

        best_val_wbmae = float("inf")
        no_improve = 0
        best_model_path = save_dir / f"t11_fold{fold}_best.pt"
        t_fold = time.perf_counter()

        for epoch in range(1, args.epochs + 1):
            train_loss = train_one_epoch(
                model,
                train_loader,
                optimizer,
                device,
                grad_clip=Config.GRAD_CLIP,
                chunk_size=args.chunk_size,
            )
            val_wbmae, _, _ = evaluate(model, val_loader, device, chunk_size=args.chunk_size)
            scheduler.step(val_wbmae)

            print(
                f"Epoch {epoch:02d}/{args.epochs:02d} | "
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
        # Nạp lại checkpoint tốt nhất để lấy đúng dự đoán OOF cho fold này
        model.load_state_dict(torch.load(best_model_path, map_location=device, weights_only=True))
        best_score, yt_fold, yp_fold = evaluate(
            model, val_loader, device, chunk_size=args.chunk_size
        )

        peak_gpu_mb = (
            float(torch.cuda.max_memory_allocated(device) / (1024**2))
            if device.type == "cuda"
            else np.nan
        )
        fold_detail = compute_full_scores(
            yt_fold,
            yp_fold,
            brain_model_name="dl_t11_cnn",
            model_variant="T11_SingleWindowCNN",
            loss_name="{'name': 'WbMAE_WeightedL1'}",
            n_total_params=total_params,
            n_trainable_params=trainable_params,
            training_time_s=fold_time_s,
            peak_gpu_memory_mb=peak_gpu_mb,
            seed=args.seed + fold,
            eval_mode="5fold_group_cv_unseen",
        )
        fold_detail["fold"] = fold
        fold_rows.append(fold_detail)
        fold_wbmaes.append(best_score)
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
        brain_model_name="dl_t11_cnn",
        model_variant="T11_SingleWindowCNN",
        loss_name="{'name': 'WbMAE_WeightedL1'}",
        n_total_params=total_params,
        n_trainable_params=trainable_params,
        training_time_s=total_cv_time_s,
        peak_gpu_memory_mb=peak_gpu_mb,
        seed=args.seed,
        eval_mode="5fold_group_cv_unseen",
    )
    row_unseen["fold_wbmae_mean"] = float(np.mean(fold_wbmaes))
    row_unseen["fold_wbmae_std"] = (
        float(np.std(fold_wbmaes, ddof=1)) if len(fold_wbmaes) > 1 else 0.0
    )
    score_rows.append(row_unseen)

    # Đánh giá thêm trên 40 bản ghi test chính thức (trung bình dự đoán 5 fold)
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

        model = SingleWindowCNN(
            in_channels=Config.IN_CHANNELS,
            d_model=args.d_model,
            dropout=args.dropout,
        ).to(device)
        for ckpt_path in best_ckpts:
            model.load_state_dict(torch.load(ckpt_path, map_location=device, weights_only=True))
            yt_test, yp_test = predict_dataset(
                model, test_loader, device, chunk_size=args.chunk_size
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
            brain_model_name="dl_t11_cnn",
            model_variant="T11_SingleWindowCNN",
            loss_name="{'name': 'WbMAE_WeightedL1'}",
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

    # Xuất báo cáo chuẩn 24 cột, chi tiết từng fold và dự đoán OOF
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

    scores_csv = out_dir / "t11_cnn_scores.csv"
    folds_csv = out_dir / "t11_cnn_folds.csv"
    oof_csv = out_dir / "t11_oof_predictions.csv"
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
    print("\n=== T11 SINGLE-WINDOW 1D-CNN RESULTS (W-bMAE, lower is better) ===")
    print(scores_df[cols_show].round(2).to_string(index=False))
    print(f"\n-> Summary scores (24 cols) : {scores_csv}")
    print(f"-> 5-fold details           : {folds_csv}")
    print(f"-> OOF predictions          : {oof_csv}")


if __name__ == "__main__":
    main()
