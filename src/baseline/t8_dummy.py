# TV3: Mô hình sàn Median & Prior-elapsed
import argparse
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold

from configs import Config
from src.eval.wbmae import compute_dataset_wbmae, compute_full_scores


def load_sessions_table(data_dir: Path) -> pd.DataFrame:
    """Đọc toàn bộ sub-*_sessions.tsv trong thư mục nm000287 (540 buổi ngủ)."""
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


def df_to_recording_dicts(df: pd.DataFrame, pred_col: str):
    """Chuyển DataFrame sang cặp dict {recording_id: array} cho src/eval/wbmae.py."""
    y_true_dict, y_pred_dict = {}, {}
    for rid, grp in df.groupby("recording_id", sort=False):
        y_true_dict[rid] = grp["y"].to_numpy(dtype=np.float64)
        y_pred_dict[rid] = grp[pred_col].to_numpy(dtype=np.float64)
    return y_true_dict, y_pred_dict


def run_t8(data_dir: Path, out_dir: Path):
    out_dir.mkdir(parents=True, exist_ok=True)
    sessions = load_sessions_table(data_dir)
    print(
        f"Tổng số buổi đo: {len(sessions)} | "
        f"Số người: {sessions['participant_id'].nunique()}"
    )
    print("Phân bố split:", sessions["split"].value_counts().to_dict())

    windows = build_window_table(sessions)
    train_win = windows[windows["split"] == "train"].reset_index(drop=True)
    test_win = windows[windows["split"] == "test"].reset_index(drop=True)

    gkf = GroupKFold(n_splits=Config.N_FOLDS)
    score_rows = []

    for variant in ["Median", "Prior-elapsed"]:
        t0 = time.perf_counter()
        oof_true, oof_pred = {}, {}
        fold_wbmaes = []

        for tr_idx, va_idx in gkf.split(
            train_win, train_win["y"], groups=train_win["participant_id"]
        ):
            tr = train_win.iloc[tr_idx]
            va = train_win.iloc[va_idx].copy()

            if variant == "Median":
                const_val = float(tr["y"].median())
                va["y_pred"] = const_val
            else:
                prior_t = float(tr.groupby("recording_id")["n2_onset"].first().median())
                va["y_pred"] = np.clip(
                    prior_t - va["elapsed_time"].to_numpy(), 0.0, Config.TARGET_CAP_SEC
                )

            yt_fold, yp_fold = df_to_recording_dicts(va, "y_pred")
            fold_score, _ = compute_dataset_wbmae(yt_fold, yp_fold)
            fold_wbmaes.append(fold_score)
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
        row_unseen["fold_wbmae_std"] = float(np.std(fold_wbmaes))
        score_rows.append(row_unseen)

        # Đánh giá thêm trên 40 bản ghi test chính thức (chế độ người quen - seen)
        if len(test_win) > 0:
            test_eval = test_win.copy()
            if variant == "Median":
                test_eval["y_pred"] = float(train_win["y"].median())
            else:
                full_prior = float(
                    train_win.groupby("recording_id")["n2_onset"].first().median()
                )
                test_eval["y_pred"] = np.clip(
                    full_prior - test_eval["elapsed_time"].to_numpy(),
                    0.0,
                    Config.TARGET_CAP_SEC,
                )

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
    out_csv = out_dir / "t8_dummy_scores.csv"
    res_df.to_csv(out_csv, index=False)

    cols_show = [
        "model_variant",
        "eval_mode",
        "test/wbmae",
        "fold_wbmae_std",
        "test/bmae",
        "test/mae",
        "test/rmse",
    ]
    print("\n=== KẾT QUẢ ĐIỂM SÀN T8 (W-bMAE, càng THẤP càng tốt) ===")
    print(res_df[cols_show].round(2).to_string(index=False))
    print(f"\nĐã lưu đầy đủ 22+ cột điểm số vào: {out_csv}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Chạy Baseline T8 (Median & Prior-elapsed)")
    parser.add_argument(
        "--data_dir",
        type=Path,
        required=True,
        help="Đường dẫn tới thư mục nm000287 chứa sub-001..sub-203",
    )
    parser.add_argument("--out_dir", type=Path, default=Path("reports"))
    args = parser.parse_args()
    run_t8(args.data_dir, args.out_dir)