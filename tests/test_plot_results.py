"""Unit test cho src/eval/plot_results.py trên cả reports/ thật lẫn dữ liệu OOF giả lập."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from configs import Config
from src.eval.plot_results import (
    compute_bin_mae_summary,
    evaluate_oof_ensemble,
    load_all_scores,
    run_all_reports,
)


def _write_synthetic_oof_suite(reports_dir: Path) -> None:
    """Tạo bộ file OOF giả lập cho T10 (LightGBM/Ridge), T11 và T12 đúng schema thực tế."""
    rng = np.random.default_rng(Config.SEED)
    t10_rows = []
    t11_rows = []
    t12_rows = []

    for p_idx in range(1, 11):
        pid = f"synth-{p_idx:03d}"
        rid = f"{pid}_ses-001"
        n_win = 15 + p_idx * 10  # trải đều qua đủ 4 bin [0-40), [40-90), [90-300), [300-600]
        n2_onset = float(n_win * Config.WINDOW_SEC)
        elapsed = np.arange(1, n_win + 1, dtype=np.float64) * float(Config.WINDOW_SEC)
        y = np.clip(n2_onset - elapsed, 0.0, float(Config.TARGET_CAP_SEC))

        # T12 chính xác hơn T11, còn LightGBM có sai số ngược pha nhẹ để ensemble cải thiện
        noise_a = rng.normal(0.0, 22.0, size=n_win)
        noise_b = -0.35 * noise_a + rng.normal(0.0, 28.0, size=n_win)
        pred_t12 = np.clip(y + noise_a, 0.0, float(Config.TARGET_CAP_SEC))
        pred_lgbm = np.clip(y + noise_b, 0.0, float(Config.TARGET_CAP_SEC))
        pred_ridge = np.clip(y + rng.normal(0.0, 45.0, size=n_win), 0.0, float(Config.TARGET_CAP_SEC))
        pred_t11 = np.clip(y + rng.normal(0.0, 38.0, size=n_win), 0.0, float(Config.TARGET_CAP_SEC))

        for w_idx in range(n_win):
            t10_rows.append(
                {
                    "participant_id": pid,
                    "recording_id": rid,
                    "elapsed_time": float(elapsed[w_idx]),
                    "y": float(y[w_idx]),
                    "pred_Ridge_EEG_plus_elapsed": float(pred_ridge[w_idx]),
                    "pred_LightGBM_EEG_only": float(pred_lgbm[w_idx]),
                    "pred_LightGBM_EEG_plus_elapsed": float(pred_lgbm[w_idx]),
                }
            )
            t11_rows.append(
                {
                    "rec_id": rid,
                    "window_idx": w_idx,
                    "elapsed_time": float(elapsed[w_idx]),
                    "y": float(y[w_idx]),
                    "y_pred": float(pred_t11[w_idx]),
                }
            )
            t12_rows.append(
                {
                    "rec_id": rid,
                    "window_idx": w_idx,
                    "elapsed_time": float(elapsed[w_idx]),
                    "y": float(y[w_idx]),
                    "y_pred": float(pred_t12[w_idx]),
                }
            )

    pd.DataFrame(t10_rows).to_csv(reports_dir / "t10_oof_predictions.csv", index=False)
    pd.DataFrame(t11_rows).to_csv(reports_dir / "t11_oof_predictions.csv", index=False)
    pd.DataFrame(t12_rows).to_csv(reports_dir / "t12_oof_predictions.csv", index=False)


def test_real_reports_leaderboard_and_fig1(tmp_path: Path):
    """Đọc toàn bộ reports/*_scores.csv thật trong repo -> gom đúng không trùng và vẽ được fig1."""
    repo_reports = Path(__file__).resolve().parents[1] / "reports"
    scores = load_all_scores(repo_reports)

    unseen = scores[scores["eval_mode"] == "5fold_group_cv_unseen"]
    # Phải có đủ các mô hình chính và không bị trùng lặp dòng
    assert unseen["model_variant"].is_unique
    expected_variants = {
        "Median",
        "OptConst_WbMAE",
        "LightGBM_EEG_plus_elapsed",
        "T11_SingleWindowCNN",
        "T12_CNNCausalGRU_EEG_only",
        "T12_CNNCausalGRU_aux",
    }
    assert expected_variants.issubset(set(unseen["model_variant"]))
    # Mô hình tốt nhất trên Unseen hiện tại là T12_CNNCausalGRU_aux
    assert unseen.iloc[0]["model_variant"] == "T12_CNNCausalGRU_aux"

    res = run_all_reports(reports_dir=repo_reports, out_dir=tmp_path)
    assert (tmp_path / "final_leaderboard.csv").is_file()
    assert res["fig1"].is_file() and res["fig1"].stat().st_size > 0
    assert res["fig_importance"] is not None and res["fig_importance"].is_file()
    assert res["fig_importance"].stat().st_size > 0


def test_full_oof_pipeline_bin_analysis_and_nested_ensemble(tmp_path: Path):
    """Kiểm thử toàn bộ luồng OOF: Biểu đồ 1..4, phân tích 4 bin và Nested 5-Fold CV Ensemble."""
    repo_reports = Path(__file__).resolve().parents[1] / "reports"
    work_reports = tmp_path / "reports"
    work_reports.mkdir()
    for csv_file in repo_reports.glob("*_scores.csv"):
        (work_reports / csv_file.name).write_text(csv_file.read_text(encoding="utf-8"), encoding="utf-8")

    _write_synthetic_oof_suite(work_reports)

    res = run_all_reports(reports_dir=work_reports, out_dir=work_reports)
    assert (work_reports / "final_leaderboard.csv").is_file()
    assert (work_reports / "bin_mae_summary.csv").is_file()
    assert (work_reports / "ensemble_oof_scores.csv").is_file()
    assert res["fig1"].is_file() and res["fig1"].stat().st_size > 0
    assert res["fig2"] is not None and res["fig2"].is_file()
    assert res["fig3"] is not None and res["fig3"].is_file()
    assert res["fig4"] is not None and res["fig4"].is_file()

    # Kiểm tra bảng bin có đủ 4 bin hữu hạn
    bin_df = res["bin_summary"]
    assert bin_df is not None and len(bin_df) >= 3
    for col in ("bin_0_40_mae", "bin_40_90_mae", "bin_90_300_mae", "bin_300_600_mae"):
        assert np.isfinite(bin_df[col]).all()

    # Kiểm tra Nested CV Ensemble thực sự chạy đủ fold và cải thiện trên dữ liệu ngược pha giả lập
    ens = res["ensemble"]
    assert ens is not None
    assert len(ens["nested_alphas"]) == Config.N_FOLDS
    assert ens["nested_wbmae"] < ens["t12_wbmae"]
    assert ens["nested_wbmae"] < ens["lgbm_wbmae"]

    # Gọi trực tiếp hàm compute_bin_mae_summary & evaluate_oof_ensemble độc lập
    t12_df = pd.read_csv(work_reports / "t12_oof_predictions.csv")
    t10_df = pd.read_csv(work_reports / "t10_oof_predictions.csv")
    lgbm_df = pd.DataFrame(
        {
            "rec_id": t10_df["recording_id"],
            "participant_id": t10_df["participant_id"],
            "window_idx": np.rint(t10_df["elapsed_time"] / Config.WINDOW_SEC).astype(int) - 1,
            "elapsed_time": t10_df["elapsed_time"],
            "y": t10_df["y"],
            "y_pred": t10_df["pred_LightGBM_EEG_plus_elapsed"],
        }
    )
    ens_direct = evaluate_oof_ensemble(t12_df, lgbm_df)
    assert np.isclose(ens_direct["nested_wbmae"], ens["nested_wbmae"])
    bin_direct = compute_bin_mae_summary({"T12_CNNCausalGRU_aux": t12_df})
    assert len(bin_direct) == 1 and np.isfinite(bin_direct["wbmae"].iloc[0])
