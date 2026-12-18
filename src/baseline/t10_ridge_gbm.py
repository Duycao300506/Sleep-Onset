# TV4: Huấn luyện Ridge & LightGBM trên 5-fold GroupKFold
"""
T10 — Huấn luyện Ridge & LightGBM trên 5-fold GroupKFold và tập test chính thức.
Đọc bảng đặc trưng từ T9, tối ưu trực tiếp W-bMAE (trọng số 10/5/3/1 theo từng buổi ngủ),
xuất bảng tổng kết gộp với T8, file chi tiết 5 fold, file dự đoán OOF và biểu đồ đặc trưng.

Cách chạy:
    python -m src.baseline.t10_ridge_gbm --features_file data_cache/eeg_features.csv.gz --out_dir reports
"""

import argparse
import sys
import time
from pathlib import Path

import lightgbm as lgb
import matplotlib
import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import RidgeCV
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

# Đảm bảo import được configs.py kể cả khi bấm nút Play (▶) trong VS Code
ROOT_DIR = Path(__file__).resolve().parents[2]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from configs import Config  # noqa: E402
from src.baseline.t8_dummy import df_to_recording_dicts  # noqa: E402
from src.eval.wbmae import compute_dataset_wbmae, compute_full_scores  # noqa: E402

try:
    from src.eval.cv import get_folds as get_cv_splits
except ImportError:
    get_cv_splits = None


def iter_folds(df: pd.DataFrame):
    """Ưu tiên dùng hàm chia fold chuẩn trong src/eval/cv.py, fallback sang GroupKFold."""
    if get_cv_splits is not None:
        try:
            return get_cv_splits(df, groups=df["participant_id"], n_splits=Config.N_FOLDS)
        except TypeError:
            pass
    gkf = GroupKFold(n_splits=Config.N_FOLDS)
    return gkf.split(df, df["y"], groups=df["participant_id"])


def compute_wbmae_sample_weights(df: pd.DataFrame) -> np.ndarray:
    """
    Tạo trọng số mẫu bám sát công thức W-bMAE (10/5/3/1) theo từng buổi ngủ.
    An toàn với mọi chỉ số dòng (index) của DataFrame đầu vào.
    """
    df_reset = df.reset_index(drop=True)
    weights = np.ones(len(df_reset), dtype=np.float64)

    for _, idx in df_reset.groupby("recording_id", sort=False).groups.items():
        pos = np.asarray(idx, dtype=np.int64)
        y_rec = df_reset.loc[pos, "y"].to_numpy(dtype=np.float64)
        w_rec = np.zeros(len(y_rec), dtype=np.float64)

        non_empty_w_sum = 0.0
        bin_masks = []
        for i, ((lo, hi), w_bin) in enumerate(zip(Config.BINS, Config.BIN_WEIGHTS, strict=True)):
            mask = (
                (y_rec >= lo) & (y_rec <= hi)
                if i == len(Config.BINS) - 1
                else (y_rec >= lo) & (y_rec < hi)
            )
            bin_masks.append((mask, float(w_bin)))
            if np.any(mask):
                non_empty_w_sum += float(w_bin)

        if non_empty_w_sum > 0:
            for mask, w_bin in bin_masks:
                cnt = int(np.sum(mask))
                if cnt > 0:
                    w_rec[mask] = w_bin / (cnt * non_empty_w_sum)
        weights[pos] = w_rec

    mean_w = float(np.mean(weights))
    return weights / mean_w if mean_w > 0 else weights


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
        objective="regression_l1",  # Tối ưu sai số tuyệt đối (L1) khớp với W-bMAE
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
    df.replace([np.inf, -np.inf], np.nan, inplace=True)

    meta_cols = {"participant_id", "recording_id", "split", "n2_onset", "y"}
    all_feat_cols = [
        c for c in df.columns
        if c not in meta_cols and pd.api.types.is_numeric_dtype(df[c])
    ]
    eeg_only_cols = [c for c in all_feat_cols if c != "elapsed_time"]

    train_df = df[df["split"] == "train"].reset_index(drop=True)
    test_df = df[df["split"] == "test"].reset_index(drop=True)

    experiments = [
        ("Ridge_EEG_only", "ridge", eeg_only_cols, "{'name': 'WeightedL2'}"),
        ("Ridge_EEG_plus_elapsed", "ridge", all_feat_cols, "{'name': 'WeightedL2'}"),
        ("LightGBM_EEG_only", "lgbm", eeg_only_cols, "{'name': 'WeightedL1'}"),
        ("LightGBM_EEG_plus_elapsed", "lgbm", all_feat_cols, "{'name': 'WeightedL1'}"),
    ]

    score_rows = []
    fold_rows = []
    oof_table = train_df[["participant_id", "recording_id", "elapsed_time", "y"]].copy()
    cv_lgbm_importances = []

    for variant, model_type, cols, loss_name in experiments:
        print(f"Running {Config.N_FOLDS}-fold CV for {variant} ({len(cols)} features)...")
        t0 = time.perf_counter()
        oof_true, oof_pred = {}, {}
        oof_vec = np.zeros(len(train_df), dtype=np.float64)
        fold_wbmaes = []

        for fold, (tr_idx, va_idx) in enumerate(iter_folds(train_df), start=1):
            tr = train_df.iloc[tr_idx].reset_index(drop=True)
            va = train_df.iloc[va_idx].reset_index(drop=True)
            w_tr = compute_wbmae_sample_weights(tr)

            t_fold = time.perf_counter()
            if model_type == "ridge":
                model = build_ridge()
                model.fit(tr[cols], tr["y"], reg__sample_weight=w_tr)
            else:
                model = build_lgbm(seed=Config.SEED + fold)
                model.fit(tr[cols], tr["y"], sample_weight=w_tr)
                if variant == "LightGBM_EEG_plus_elapsed":
                    cv_lgbm_importances.append(model.feature_importances_)
            fold_fit_s = time.perf_counter() - t_fold

            raw_pred = model.predict(va[cols])
            va["y_pred"] = causal_smooth(va, raw_pred, span=smooth_span)
            oof_vec[va_idx] = va["y_pred"].to_numpy(dtype=np.float64)

            yt_fold, yp_fold = df_to_recording_dicts(va, "y_pred")
            fold_score, _ = compute_dataset_wbmae(yt_fold, yp_fold)
            fold_wbmaes.append(fold_score)

            # Lưu chi tiết điểm của từng fold
            n_params = len(cols) + 1 if model_type == "ridge" else 250 * 15
            fold_detail = compute_full_scores(
                yt_fold,
                yp_fold,
                brain_model_name=f"baseline_{model_type}",
                model_variant=variant,
                loss_name=loss_name,
                n_total_params=n_params,
                n_trainable_params=n_params,
                training_time_s=fold_fit_s,
                seed=Config.SEED + fold,
                eval_mode="5fold_group_cv_unseen",
            )
            fold_detail["fold"] = fold
            fold_rows.append(fold_detail)

            oof_true.update(yt_fold)
            oof_pred.update(yp_fold)

        oof_table[f"pred_{variant}"] = oof_vec
        elapsed_cv_sec = time.perf_counter() - t0
        n_params = len(cols) + 1 if model_type == "ridge" else 250 * 15

        row_unseen = compute_full_scores(
            oof_true,
            oof_pred,
            brain_model_name=f"baseline_{model_type}",
            model_variant=variant,
            loss_name=loss_name,
            n_total_params=n_params,
            n_trainable_params=n_params,
            training_time_s=elapsed_cv_sec,
            seed=Config.SEED,
            eval_mode="5fold_group_cv_unseen",
        )
        row_unseen["fold_wbmae_mean"] = float(np.mean(fold_wbmaes))
        row_unseen["fold_wbmae_std"] = (
            float(np.std(fold_wbmaes, ddof=1)) if len(fold_wbmaes) > 1 else 0.0
        )
        score_rows.append(row_unseen)

        # Huấn luyện trên toàn bộ tập train và kiểm tra trên tập test chính thức (Seen)
        if len(test_df) > 0:
            w_full = compute_wbmae_sample_weights(train_df)
            t_full = time.perf_counter()
            if model_type == "ridge":
                model_full = build_ridge()
                model_full.fit(train_df[cols], train_df["y"], reg__sample_weight=w_full)
            else:
                model_full = build_lgbm(seed=Config.SEED)
                model_full.fit(train_df[cols], train_df["y"], sample_weight=w_full)
            full_fit_sec = time.perf_counter() - t_full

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
                training_time_s=full_fit_sec,
                seed=Config.SEED,
                eval_mode="official_test_seen",
            )
            row_seen["fold_wbmae_mean"] = row_seen["test/wbmae"]
            row_seen["fold_wbmae_std"] = 0.0
            score_rows.append(row_seen)

    res_t10 = pd.DataFrame(score_rows)
    folds_df = pd.DataFrame(fold_rows)

    out_csv = out_dir / "t10_ridge_gbm_scores.csv"
    folds_csv = out_dir / "t10_ridge_gbm_folds.csv"
    oof_csv = out_dir / "t10_oof_predictions.csv"

    res_t10.to_csv(out_csv, index=False)
    folds_df.to_csv(folds_csv, index=False)
    oof_table.to_csv(oof_csv, index=False)

    # Gộp chung với bảng T8 (nếu đã chạy T8 trong cùng out_dir)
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
    print("\n=== BASELINE SUMMARY (W-bMAE, lower is better) ===")
    print(
        combined[combined["eval_mode"] == "5fold_group_cv_unseen"][cols_show]
        .sort_values("test/wbmae")
        .round(3)
        .to_string(index=False)
    )
    if (combined["eval_mode"] == "official_test_seen").any():
        print("\n--- Official Test Seen (40 recordings) ---")
        print(
            combined[combined["eval_mode"] == "official_test_seen"][cols_show]
            .sort_values("test/wbmae")
            .round(3)
            .to_string(index=False)
        )

    print(f"\n-> T10 summary scores   : {out_csv}")
    print(f"-> T10 5-fold details   : {folds_csv}")
    print(f"-> T10 OOF predictions  : {oof_csv}")

    # Lưu CSV & vẽ biểu đồ Top 15 đặc trưng quan trọng nhất (trung bình qua 5 fold CV)
    if cv_lgbm_importances:
        mean_imp = np.mean(cv_lgbm_importances, axis=0)
        std_imp = np.std(cv_lgbm_importances, axis=0, ddof=1) if len(cv_lgbm_importances) > 1 else np.zeros_like(mean_imp)
        imp_df = pd.DataFrame({
            "feature": all_feat_cols,
            "importance_mean": mean_imp,
            "importance_std": std_imp,
        }).sort_values("importance_mean", ascending=False)
        imp_csv = out_dir / "t10_feature_importance.csv"
        imp_df.to_csv(imp_csv, index=False)

        top15 = imp_df.head(15).iloc[::-1]
        plt.figure(figsize=(9.2, 5.6))
        plt.barh(top15["feature"], top15["importance_mean"], xerr=top15["importance_std"], capsize=3)
        plt.title("Top 15 Most Important Features (LightGBM — W-bMAE, 5-Fold Mean ± Std)")
        plt.xlabel("Mean Feature Importance (Split Count)")
        plt.grid(axis="x", linestyle="--", alpha=0.35)
        plt.tight_layout()
        fig_path = out_dir / "t10_feature_importance.png"
        plt.savefig(fig_path, dpi=180)
        plt.close()
        print(f"-> Feature importance   : {imp_csv}")
        print(f"-> Feature plot         : {fig_path}")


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