# TV4: Huấn luyện Ridge & LightGBM trên 5-fold GroupKFold
import argparse
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import lightgbm as lgb
from sklearn.impute import SimpleImputer
from sklearn.linear_model import RidgeCV
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from configs import Config
from src.baseline.t8_dummy import df_to_recording_dicts
from src.eval.wbmae import compute_dataset_wbmae, compute_full_scores


def compute_wbmae_sample_weights(df: pd.DataFrame) -> np.ndarray:
    """
    Tạo trọng số mẫu bám sát công thức W-bMAE (10/5/3/1) để khi học,
    mô hình tập trung đoán chính xác giai đoạn sát lúc ngủ [0, 40s).
    """
    weights = np.ones(len(df), dtype=np.float64)
    for _, idx in df.groupby("recording_id", sort=False).groups.items():
        y_rec = df.loc[idx, "y"].to_numpy(dtype=np.float64)
        w_rec = np.zeros(len(y_rec), dtype=np.float64)

        non_empty_w_sum = 0.0
        bin_masks = []
        for i, ((lo, hi), w_bin) in enumerate(zip(Config.BINS, Config.BIN_WEIGHTS)):
            mask = (
                (y_rec >= lo) & (y_rec <= hi)
                if i == len(Config.BINS) - 1
                else (y_rec >= lo) & (y_rec < hi)
            )
            bin_masks.append((mask, w_bin))
            if np.any(mask):
                non_empty_w_sum += w_bin

        if non_empty_w_sum > 0:
            for mask, w_bin in bin_masks:
                cnt = int(np.sum(mask))
                if cnt > 0:
                    w_rec[mask] = w_bin / (cnt * non_empty_w_sum)
        weights[idx] = w_rec

    return weights / np.mean(weights)


def causal_smooth(df: pd.DataFrame, raw_preds: np.ndarray, span: int = 6) -> np.ndarray:
    """Làm mượt dự đoán theo thời gian cho từng buổi ngủ (chỉ nhìn quá khứ)."""
    tmp = pd.DataFrame({"recording_id": df["recording_id"].values, "pred": raw_preds})
    smoothed = (
        tmp.groupby("recording_id", sort=False)["pred"]
        .transform(lambda s: s.ewm(span=span, adjust=False).mean())
        .to_numpy(dtype=np.float64)
    )
    return np.clip(smoothed, 0.0, Config.TARGET_CAP_SEC)


def build_ridge():
    return Pipeline(
        [
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            ("reg", RidgeCV(alphas=np.logspace(-1, 5, 25))),
        ]
    )


def build_lgbm(seed: int):
    return lgb.LGBMRegressor(
        objective="regression_l1",  # Tối ưu sai số tuyệt đối (L1) khớp với MAE
        n_estimators=250,
        learning_rate=0.04,
        num_leaves=15,
        max_depth=4,
        min_child_samples=50,
        subsample=0.8,
        subsample_freq=1,
        colsample_bytree=0.7,
        reg_alpha=1.0,
        reg_lambda=5.0,
        random_state=seed,
        n_jobs=-1,
        verbose=-1,
    )


def run_t10(features_file: Path, out_dir: Path, smooth_span: int = 6):
    out_dir.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(features_file)

    meta_cols = {"participant_id", "recording_id", "split", "n2_onset", "y"}
    all_feat_cols = [c for c in df.columns if c not in meta_cols]
    eeg_only_cols = [c for c in all_feat_cols if c != "elapsed_time"]

    train_df = df[df["split"] == "train"].reset_index(drop=True)
    test_df = df[df["split"] == "test"].reset_index(drop=True)

    gkf = GroupKFold(n_splits=Config.N_FOLDS)
    experiments = [
        ("Ridge_EEG_only", "ridge", eeg_only_cols, "{'name': 'WeightedL2'}"),
        ("Ridge_EEG_plus_elapsed", "ridge", all_feat_cols, "{'name': 'WeightedL2'}"),
        ("LightGBM_EEG_only", "lgbm", eeg_only_cols, "{'name': 'WeightedL1'}"),
        ("LightGBM_EEG_plus_elapsed", "lgbm", all_feat_cols, "{'name': 'WeightedL1'}"),
    ]

    score_rows = []
    final_lgbm_model = None

    for variant, model_type, cols, loss_name in experiments:
        print(f"Đang chạy 5-fold CV cho {variant} ({len(cols)} đặc trưng)...")
        t0 = time.perf_counter()
        oof_true, oof_pred = {}, {}
        fold_wbmaes = []

        for fold, (tr_idx, va_idx) in enumerate(
            gkf.split(train_df, train_df["y"], groups=train_df["participant_id"]), 1
        ):
            tr = train_df.iloc[tr_idx].reset_index(drop=True)
            va = train_df.iloc[va_idx].reset_index(drop=True)
            w_tr = compute_wbmae_sample_weights(tr)

            if model_type == "ridge":
                model = build_ridge()
                model.fit(tr[cols], tr["y"], reg__sample_weight=w_tr)
            else:
                model = build_lgbm(seed=Config.SEED + fold)
                model.fit(tr[cols], tr["y"], sample_weight=w_tr)

            raw_pred = model.predict(va[cols])
            va["y_pred"] = causal_smooth(va, raw_pred, span=smooth_span)

            yt_fold, yp_fold = df_to_recording_dicts(va, "y_pred")
            fold_score, _ = compute_dataset_wbmae(yt_fold, yp_fold)
            fold_wbmaes.append(fold_score)
            oof_true.update(yt_fold)
            oof_pred.update(yp_fold)

        elapsed_sec = time.perf_counter() - t0
        n_params = len(cols) + 1 if model_type == "ridge" else 250 * 15

        row_unseen = compute_full_scores(
            oof_true,
            oof_pred,
            brain_model_name=f"baseline_{model_type}",
            model_variant=variant,
            loss_name=loss_name,
            n_total_params=n_params,
            n_trainable_params=n_params,
            training_time_s=elapsed_sec,
            seed=Config.SEED,
            eval_mode="5fold_group_cv_unseen",
        )
        row_unseen["fold_wbmae_mean"] = float(np.mean(fold_wbmaes))
        row_unseen["fold_wbmae_std"] = float(np.std(fold_wbmaes))
        score_rows.append(row_unseen)

        # Huấn luyện trên toàn bộ 500 buổi train và kiểm tra trên 40 buổi test (Seen)
        if len(test_df) > 0:
            w_full = compute_wbmae_sample_weights(train_df)
            if model_type == "ridge":
                model_full = build_ridge()
                model_full.fit(train_df[cols], train_df["y"], reg__sample_weight=w_full)
            else:
                model_full = build_lgbm(seed=Config.SEED)
                model_full.fit(train_df[cols], train_df["y"], sample_weight=w_full)
                if variant == "LightGBM_EEG_plus_elapsed":
                    final_lgbm_model = model_full

            test_eval = test_df.copy()
            test_eval["y_pred"] = causal_smooth(
                test_eval, model_full.predict(test_eval[cols]), span=smooth_span
            )
            yt_test, yp_test = df_to_recording_dicts(test_eval, "y_pred")
            row_seen = compute_full_scores(
                yt_test,
                yp_test,
                brain_model_name=f"baseline_{model_type}",
                model_variant=variant,
                loss_name=loss_name,
                n_total_params=n_params,
                n_trainable_params=n_params,
                training_time_s=elapsed_sec,
                seed=Config.SEED,
                eval_mode="official_test_seen",
            )
            row_seen["fold_wbmae_mean"] = row_seen["test/wbmae"]
            row_seen["fold_wbmae_std"] = 0.0
            score_rows.append(row_seen)

    res_t10 = pd.DataFrame(score_rows)
    out_csv = out_dir / "t10_ridge_gbm_scores.csv"
    res_t10.to_csv(out_csv, index=False)

    # Gộp chung với bảng T8 (nếu đã chạy T8) để xuất 1 bảng tổng kết đẹp cho nhóm
    t8_csv = out_dir / "t8_dummy_scores.csv"
    if t8_csv.exists():
        combined = pd.concat([pd.read_csv(t8_csv), res_t10], ignore_index=True)
        combined.to_csv(out_dir / "baseline_all_scores.csv", index=False)
    else:
        combined = res_t10

    cols_show = [
        "model_variant",
        "eval_mode",
        "test/wbmae",
        "fold_wbmae_std",
        "test/bmae",
        "test/mae",
        "test/r2_score",
    ]
    print("\n=== BẢNG TỔNG KẾT BASELINE (W-bMAE, càng THẤP càng tốt) ===")
    print(
        combined[combined["eval_mode"] == "5fold_group_cv_unseen"][cols_show]
        .sort_values("test/wbmae")
        .round(3)
        .to_string(index=False)
    )
    print("\n--- Chế độ người quen (40 buổi test) ---")
    print(
        combined[combined["eval_mode"] == "official_test_seen"][cols_show]
        .sort_values("test/wbmae")
        .round(3)
        .to_string(index=False)
    )
    print(f"\nĐã lưu bảng điểm tại: {out_dir}")

    # Vẽ biểu đồ Top 15 đặc trưng quan trọng nhất của LightGBM
    if final_lgbm_model is not None:
        imp = pd.Series(final_lgbm_model.feature_importances_, index=all_feat_cols)
        top15 = imp.nlargest(15).sort_values()

        plt.figure(figsize=(8, 5))
        top15.plot(kind="barh")
        plt.title("Top 15 đặc trưng quan trọng nhất (LightGBM - W-bMAE)")
        plt.xlabel("Mức độ quan trọng (Split count)")
        plt.tight_layout()
        fig_path = out_dir / "t10_feature_importance.png"
        plt.savefig(fig_path, dpi=150)
        plt.close()
        print(f"Đã lưu biểu đồ đặc trưng tại: {fig_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Chạy T10: Huấn luyện Ridge & LightGBM")
    parser.add_argument(
        "--features_file",
        type=Path,
        default=Path("data_cache/eeg_features.csv.gz"),
    )
    parser.add_argument("--out_dir", type=Path, default=Path("reports"))
    parser.add_argument("--smooth_span", type=int, default=6)
    args = parser.parse_args()
    run_t10(args.features_file, args.out_dir, args.smooth_span)