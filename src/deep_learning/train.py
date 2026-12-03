"""Script huấn luyện mô hình T12 (CNN + Causal GRU) cho dự án Sleep Onset Prediction.

Sử dụnng
    python -m src.deep_learning.train --epochs 20 --batch_size 4
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

from configs import Config
from src.data.dataset import SleepSequenceDataset, WindowStore, collate_sequences
from src.deep_learning.t12_cnn_gru import CNNCausalGRU
from src.eval.wbmae import compute_dataset_wbmae


def train_one_epoch(model, dataloader, optimizer, device):
    model.train()
    total_loss = 0.0
    total_valid_steps = 0

    for batch in dataloader:
        x = batch["x"].to(device)
        y = batch["y"].to(device)
        w = batch["w"].to(device)
        mask = batch["mask"].to(device)

        optimizer.zero_grad()

        # Mô hình xử lý chuỗi trực tiếp (B, L, C, T)
        preds = model(x)

        # Tính Weighted L1 Loss có tính đến mask (loại bỏ các vị trí padding)
        abs_err = (preds - y).abs()
        loss = (w * abs_err * mask.float()).sum() / x.size(0)

        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()

        total_loss += loss.item() * mask.sum().item()
        total_valid_steps += mask.sum().item()

    return total_loss / max(total_valid_steps, 1)


@torch.no_grad()
def evaluate(model, dataloader, device):
    """Đánh giá trên tập validation, tính W-bMAE chính thức theo từng rec_id."""
    model.eval()
    y_true_dict = {}
    y_pred_dict = {}

    for batch in dataloader:
        x = batch["x"].to(device)
        y = batch["y"]
        mask = batch["mask"]
        rec_ids = batch["rec_id"]

        # Chạy dự đoán
        preds = model(x).cpu()

        for i in range(len(preds)):
            rid = rec_ids[i]
            valid_len = mask[i].sum().item()
            if valid_len > 0:
                p_arr = np.clip(preds[i, :valid_len].numpy().astype(np.float64), 0.0, 600.0)
                t_arr = y[i, :valid_len].numpy().astype(np.float64)
                
                y_pred_dict[rid] = p_arr
                y_true_dict[rid] = t_arr

    # Gọi hàm tính W-bMAE chuẩn dạng dictionary theo yêu cầu của module đánh giá
    mean_score, _ = compute_dataset_wbmae(y_true_dict, y_pred_dict)
    return mean_score


def main():
    parser = argparse.ArgumentParser(description="Huấn luyện mô hình T12 CNN + Causal GRU")
    parser.add_argument("--processed_dir", type=str, default=Config.PROCESSED_DIR)
    parser.add_argument("--save_dir", type=str, default="checkpoints")
    parser.add_argument("--batch_size", type=int, default=4)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--d_model", type=int, default=128)
    parser.add_argument("--gru_hidden", type=int, default=128)
    parser.add_argument("--num_workers", type=int, default=0)
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"=== Huấn luyện T12 trên thiết bị: {device} ===")

    processed_dir = Path(args.processed_dir)
    save_dir = Path(args.save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)

    # Đọc labels.csv đã có sẵn cột 'fold' từ Phần 1
    labels_df = pd.read_csv(processed_dir / "labels.csv")
    if "fold" not in labels_df.columns:
        raise ValueError("labels.csv chưa có cột 'fold'. Hãy chắc chắn đã chạy export.py trước!")

    folds = sorted(labels_df["fold"].unique())
    fold_scores = []

    # Khởi tạo WindowStore để cache dữ liệu .npz trong RAM
    all_rec_ids = labels_df["rec_id"].tolist()
    print(f"Đang nạp WindowStore cho {len(all_rec_ids)} bản ghi...")
    store = WindowStore(processed_dir, all_rec_ids, preload=True)

    for fold in folds:
        print(f"\n--- BẮT ĐẦU FOLD {fold} / {len(folds) - 1} ---")
        train_ids = labels_df[labels_df["fold"] != fold]["rec_id"].tolist()
        val_ids = labels_df[labels_df["fold"] == fold]["rec_id"].tolist()

        train_ds = SleepSequenceDataset(processed_dir, train_ids, train=True, store=store)
        val_ds = SleepSequenceDataset(processed_dir, val_ids, train=False, store=store)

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

        # Khởi tạo mô hình T12 (CNN + Causal GRU)
        model = CNNCausalGRU(
            in_channels=4,
            d_model=args.d_model,
            gru_hidden=args.gru_hidden,
            gru_layers=1,
            dropout=0.2,
        ).to(device)

        optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer, mode="min", factor=0.5, patience=3
        )

        best_val_wbmae = float("inf")
        best_model_path = save_dir / f"t12_fold{fold}_best.pt"

        for epoch in range(1, args.epochs + 1):
            train_loss = train_one_epoch(model, train_loader, optimizer, device)
            val_wbmae = evaluate(model, val_loader, device)

            scheduler.step(val_wbmae)

            print(
                f"Epoch {epoch:02d}/{args.epochs:02d} | "
                f"Train Loss: {train_loss:.4f} | "
                f"Val W-bMAE: {val_wbmae:.2f}"
            )

            if val_wbmae < best_val_wbmae:
                best_val_wbmae = val_wbmae
                torch.save(model.state_dict(), best_model_path)

        print(f"--> Fold {fold} hoàn tất. Best Val W-bMAE: {best_val_wbmae:.2f}")
        fold_scores.append(best_val_wbmae)

    mean_score = np.mean(fold_scores)
    std_score = np.std(fold_scores)
    print(f"\n========================================")
    print(f"KẾT QUẢ TRUNG BÌNH 5-FOLD (W-bMAE): {mean_score:.2f} ± {std_score:.2f}")
    print(f"========================================")

    # Lưu báo cáo điểm số các fold
    report_df = pd.DataFrame({
        "fold": list(range(len(fold_scores))) + ["mean", "std"],
        "wbmae": fold_scores + [mean_score, std_score],
    })
    os.makedirs("reports", exist_ok=True)
    report_df.to_csv("reports/t12_cnn_gru_scores.csv", index=False)


if __name__ == "__main__":
    main()
