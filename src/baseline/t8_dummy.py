"""
T8 — Dummy Baselines (Median, Prior-elapsed, OptConst_WbMAE)
Hỗ trợ 2 chế độ đầu vào:
  1) Chạy trực tiếp trên nhãn trong thư mục raw BIDS (nm000287):
       python -m src.baseline.t8_dummy --data_dir "D:/path/to/nm000287"
  2) Chạy trên file metadata đã làm sạch từ nhóm Phần 1 (.csv hoặc .parquet):
       python -m src.baseline.t8_dummy --clean_meta "data/clean_windows_meta.parquet"
"""

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold

# Đảm bảo import được configs.py kể cả khi bấm nút Play (▶) trong VS Code
ROOT_DIR = Path(__file__).resolve().parents[2]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from configs import Config  # noqa: E402
from src.eval.wbmae import compute_dataset_wbmae, compute_full_scores  # noqa: E402

try:
    from src.eval.cv import get_folds as get_cv_splits
except ImportError:
    get_cv_splits = None

BINS = getattr(Config, "BINS", [(0, 40), (40, 90), (90, 300), (300, 600)])
BIN_WEIGHTS = getattr(Config, "BIN_WEIGHTS", [10.0, 5.0, 3.0, 1.0])


# ==============================================================================
# 1. ĐỌC DỮ LIỆU: RAW BIDS (nm000287) HOẶC CLEAN DATA TỪ PHẦN 1
# ==============================================================================
def load_sessions_table(data_dir: Path) -> pd.DataFrame:
    """Đọc toàn bộ sub-*_sessions.tsv trong thư mục raw nm000287."""
    rows = []
    for tsv_path in sorted(data_dir.glob("sub-*/sub-*_sessions.tsv")):
        sub_id = tsv_path.parent.name
        df_s = pd.read_csv(tsv_path, sep="\t")
        df_s["participant_id"] = sub_id
        df_s["recording_id"] = sub_id + "_" + df_s["session_id"].astype(str)
        rows.append(df_s)

    if not rows:
        raise FileNotFoundError(
            f"Không tìm thấy file sub-*/sub-*_sessions.tsv trong: {data_dir}"
        )

    sessions = pd.concat(rows, ignore_index=True)
    sessions = sessions.dropna(subset=["n2_onset"]).reset_index(drop=True)
    return sessions


def build_window_table(sessions_df: pd.DataFrame) -> pd.DataFrame:
    """Cắt từng buổi ngủ thành cửa sổ 5 giây không chồng lấn, dừng tại n2_onset."""
    parts = []
    win_sec = float(Config.WINDOW_SEC)

    for row in sessions_df.itertuples(index=False):
        n_win = int(float(row.n2_onset) // win_sec)
        if n_win <= 0:
            continue
        elapsed = np.arange(1, n_win + 1, dtype=np.float64) * win_sec
        y = np.clip(float(row.n2_onset) - elapsed, 0.0, Config.TARGET_CAP_SEC)
        parts.append(
            pd.DataFrame(
                {
                    "participant_id": row.participant_id,
                    "recording_id": row.recording_id,
                    "split": row.split,
                    "elapsed_time": elapsed,
                    "n2_onset": float(row.n2_onset),
                    "y": y,
                }
            )
        )

    return pd.concat(parts, ignore_index=True)


def load_clean_windows(meta_path: Path) -> pd.DataFrame:
    """
    Đọc file metadata cửa sổ đã làm sạch từ Phần 1 (.csv hoặc .parquet)
    và chuẩn hóa tên cột để khớp 100% với luồng chạy của T8.
    """
    if not meta_path.exists():
        raise FileNotFoundError(f"Không tìm thấy file clean data: {meta_path}")

    df = pd.read_parquet(meta_path) if meta_path.suffix == ".parquet" else pd.read_csv(meta_path)
    required = {"participant_id", "recording_id", "y"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"File clean data thiếu cột bắt buộc: {missing}")

    df = df.copy()
    df["y"] = np.clip(df["y"].to_numpy(dtype=np.float64), 0.0, Config.TARGET_CAP_SEC)

    # Chuẩn hóa cột thời gian đã nằm (elapsed_time)
    if "elapsed_time" not in df.columns:
        if "elapsed_sec" in df.columns:
            df["elapsed_time"] = df["elapsed_sec"].astype(np.float64)
        elif "window_idx" in df.columns:
            df["elapsed_time"] = (df["window_idx"].astype(np.float64) + 1.0) * float(Config.WINDOW_SEC)
        else:
            raise ValueError("File clean data cần có cột 'elapsed_time', 'elapsed_sec' hoặc 'window_idx'.")

    # Nếu chưa có cột split thì mặc định toàn bộ vào tập train để chạy 5-fold CV
    if "split" not in df.columns:
        df["split"] = "train"

    # Nếu chưa có cột n2_onset thì suy ngược chính xác từ cửa sổ cuối cùng của mỗi buổi đo
    if "n2_onset" not in df.columns:
        last_rows = df.sort_values("elapsed_time").groupby("recording_id", sort=False).tail(1)
        onset_map = dict(
            zip(last_rows["recording_id"], last_rows["elapsed_time"] + last_rows["y"], strict=True)
        )
        df["n2_onset"] = df["recording_id"].map(onset_map).astype(np.float64)

    return df.reset_index(drop=True)


# ==============================================================================
# 2. HÀM HỖ TRỢ CHIA FOLD, CHUYỂN DICT & TÌM HẰNG SỐ TỐI ƯU W-bMAE
# ==============================================================================
def iter_folds(df: pd.DataFrame):
    """Ưu tiên dùng hàm chia fold trong src/eval/cv.py, tự fallback về GroupKFold chuẩn."""
    if get_cv_splits is not None:
        try:
            return get_cv_splits(df, groups=df["participant_id"], n_splits=Config.N_FOLDS)
        except TypeError:
            pass
    gkf = GroupKFold(n_splits=Config.N_FOLDS)
    return gkf.split(df, df["y"], groups=df["participant_id"])


def df_to_recording_dicts(df: pd.DataFrame, pred_col: str):
    """Chuyển DataFrame sang cặp dict {recording_id: array} cho src/eval/wbmae.py."""
    y_true_dict, y_pred_dict = {}, {}
    for rid, grp in df.groupby("recording_id", sort=False):
        y_true_dict[rid] = grp["y"].to_numpy(dtype=np.float64)
        y_pred_dict[rid] = grp[pred_col].to_numpy(dtype=np.float64)
    return y_true_dict, y_pred_dict


def find_optimal_wbmae_constant(y_train: np.ndarray) -> float:
    """Tìm hằng số c tối ưu trên [0, TARGET_CAP_SEC] giúp cực tiểu hóa W-bMAE trên tập train."""
    y_clip = np.clip(y_train, 0.0, Config.TARGET_CAP_SEC)
    candidates = np.arange(0.0, Config.TARGET_CAP_SEC + 1.0, 1.0)
    total_weighted_mae = np.zeros_like(candidates, dtype=np.float64)
    total_weight = 0.0

    for idx, ((low, high), w) in enumerate(zip(BINS, BIN_WEIGHTS, strict=True)):
        if idx < len(BINS) - 1:
            mask = (y_clip >= low) & (y_clip < high)
        else:
            mask = (y_clip >= low) & (y_clip <= high)

        if np.any(mask):
            y_bin = y_clip[mask]
            bin_maes = np.array(
                [np.mean(np.abs(y_bin - c)) for c in candidates], dtype=np.float64
            )
            total_weighted_mae += float(w) * bin_maes
            total_weight += float(w)

    if total_weight == 0.0:
        return float(np.median(y_clip))

    best_idx = int(np.argmin(total_weighted_mae / total_weight))
    return float(candidates[best_idx])


def predict_variant(variant: str, train_df: pd.DataFrame, eval_df: pd.DataFrame) -> np.ndarray:
    """Sinh dự đoán cho từng mô hình sàn và chặn trần về [0, TARGET_CAP_SEC]."""
    y_tr = train_df["y"].to_numpy(dtype=np.float64)
    n_eval = len(eval_df)

    if variant == "Median":
        preds = np.full(n_eval, float(np.median(y_tr)), dtype=np.float64)
    elif variant == "Prior-elapsed":
        prior_t = float(train_df.groupby("recording_id")["n2_onset"].first().median())
        preds = prior_t - eval_df["elapsed_time"].to_numpy(dtype=np.float64)
    elif variant == "OptConst_WbMAE":
        opt_c = find_optimal_wbmae_constant(y_tr)
        preds = np.full(n_eval, opt_c, dtype=np.float64)
    else:
        raise ValueError(f"Không hỗ trợ variant: {variant}")

    return np.clip(preds, 0.0, Config.TARGET_CAP_SEC)


# ==============================================================================
# 3. CHẠY ĐÁNH GIÁ & XUẤT BẢNG ĐIỂM CHUẨN
# ==============================================================================
def run_t8(windows: pd.DataFrame, out_dir: Path):
    out_dir.mkdir(parents=True, exist_ok=True)
    n_recordings = windows["recording_id"].nunique()
    n_participants = windows["participant_id"].nunique()
    split_counts = windows.groupby("recording_id")["split"].first().value_counts().to_dict()

    print(
        f"Total windows: {len(windows)} | "
        f"Total recordings: {n_recordings} | "
        f"Participants: {n_participants}"
    )
    print("Split distribution (recordings):", split_counts)

    train_win = windows[windows["split"] == "train"].reset_index(drop=True)
    test_win = windows[windows["split"] == "test"].reset_index(drop=True)

    variants = ["Median", "Prior-elapsed", "OptConst_WbMAE"]
    score_rows = []
    fold_rows = []

    for variant in variants:
        t0 = time.perf_counter()
        oof_true, oof_pred = {}, {}
        fold_wbmaes = []

        for fold_idx, (tr_idx, va_idx) in enumerate(iter_folds(train_win), start=1):
            tr = train_win.iloc[tr_idx]
            va = train_win.iloc[va_idx].copy()
            va["y_pred"] = predict_variant(variant, tr, va)

            yt_fold, yp_fold = df_to_recording_dicts(va, "y_pred")
            fold_score, _ = compute_dataset_wbmae(yt_fold, yp_fold)
            fold_wbmaes.append(fold_score)

            fold_detail = compute_full_scores(
                yt_fold,
                yp_fold,
                brain_model_name="baseline_t8",
                model_variant=variant,
                loss_name="{'name': 'None'}",
                n_total_params=1,
                n_trainable_params=1,
                training_time_s=0.0,
                seed=Config.SEED,
                eval_mode="5fold_group_cv_unseen",
            )
            fold_detail["fold"] = fold_idx
            fold_rows.append(fold_detail)

            oof_true.update(yt_fold)
            oof_pred.update(yp_fold)

        elapsed_sec = time.perf_counter() - t0
        row_unseen = compute_full_scores(
            oof_true,
            oof_pred,
            brain_model_name="baseline_t8",
            model_variant=variant,
            loss_name="{'name': 'None'}",
            n_total_params=1,
            n_trainable_params=1,
            training_time_s=elapsed_sec,
            seed=Config.SEED,
            eval_mode="5fold_group_cv_unseen",
        )
        row_unseen["fold_wbmae_mean"] = float(np.mean(fold_wbmaes))
        row_unseen["fold_wbmae_std"] = (
            float(np.std(fold_wbmaes, ddof=1)) if len(fold_wbmaes) > 1 else 0.0
        )
        score_rows.append(row_unseen)

        # Đánh giá thêm trên tập test chính thức (chế độ người quen - official_test_seen)
        if len(test_win) > 0:
            test_eval = test_win.copy()
            test_eval["y_pred"] = predict_variant(variant, train_win, test_eval)
            yt_test, yp_test = df_to_recording_dicts(test_eval, "y_pred")

            row_seen = compute_full_scores(
                yt_test,
                yp_test,
                brain_model_name="baseline_t8",
                model_variant=variant,
                loss_name="{'name': 'None'}",
                n_total_params=1,
                n_trainable_params=1,
                training_time_s=elapsed_sec,
                seed=Config.SEED,
                eval_mode="official_test_seen",
            )
            row_seen["fold_wbmae_mean"] = row_seen["test/wbmae"]
            row_seen["fold_wbmae_std"] = 0.0
            score_rows.append(row_seen)

    res_df = pd.DataFrame(score_rows)
    folds_df = pd.DataFrame(fold_rows)

    out_summary = out_dir / "t8_dummy_scores.csv"
    out_folds = out_dir / "t8_dummy_folds.csv"
    res_df.to_csv(out_summary, index=False)
    folds_df.to_csv(out_folds, index=False)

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
    print("\n=== T8 DUMMY BASELINE RESULTS (W-bMAE, lower is better) ===")
    print(res_df[cols_show].round(2).to_string(index=False))
    print(f"\n-> Summary scores (24 cols) : {out_summary}")
    print(f"-> 5-fold details           : {out_folds}")


def main():
    parser = argparse.ArgumentParser(
        description="Chạy Baseline T8 (Median, Prior-elapsed, OptConst_WbMAE)"
    )
    input_group = parser.add_mutually_exclusive_group(required=True)
    input_group.add_argument(
        "--data_dir",
        type=Path,
        help="Đường dẫn tới thư mục raw BIDS nm000287 chứa sub-001..sub-203",
    )
    input_group.add_argument(
        "--clean_meta",
        type=Path,
        help="Đường dẫn tới file metadata cửa sổ đã làm sạch từ Phần 1 (.csv/.parquet)",
    )
    parser.add_argument(
        "--out_dir",
        type=Path,
        default=Path("outputs/baseline"),
        help="Thư mục lưu file CSV kết quả",
    )
    args = parser.parse_args()

    if args.data_dir is not None:
        sessions = load_sessions_table(args.data_dir)
        windows = build_window_table(sessions)
    else:
        windows = load_clean_windows(args.clean_meta)

    run_t8(windows, args.out_dir)


if __name__ == "__main__":
    main()