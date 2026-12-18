"""Tổng hợp bảng xếp hạng mô hình, vẽ biểu đồ báo cáo và thử nghiệm Ensemble OOF.

Đầu vào:
    - Các file bảng điểm `reports/*_scores.csv` (T8, T10, T11, T12_EEG_only, T12_aux).
    - (Tùy chọn, có sẵn trên máy local sau khi train) các file dự đoán OOF:
        * `reports/t10_oof_predictions.csv`
        * `reports/t11_oof_predictions.csv`
        * `reports/t12_oof_predictions.csv`
        * `outputs/t12_no_aux/t12_oof_predictions.csv` (hoặc `reports/t12_eeg_only_oof_predictions.csv`)

Đầu ra (lưu trong `--out_dir`, mặc định `reports/`):
    1. `final_leaderboard.csv`        — Bảng tổng hợp tất cả mô hình (Unseen & Seen), sắp theo W-bMAE.
    2. `fig1_model_comparison.png`    — Bar chart 2 khung (toàn cảnh + phóng to 0-70s) so sánh T8 -> T12.
    3. `fig2_oof_countdown_curves.png`— Đường cong Predicted vs. True time-to-N2 trên 4 buổi ngủ tiêu biểu.
    4. `fig3_bin_mae_analysis.png`    — Phân tích MAE & đóng góp trọng số theo 4 bin W-bMAE (10/5/3/1).
    5. `bin_mae_summary.csv`          — Bảng số liệu MAE chi tiết theo từng bin.
    6. `ensemble_oof_scores.csv` & `fig4_ensemble_blend.png`
                                      — Thử nghiệm blend OOF (T12 + LightGBM) có kiểm chứng Nested 5-Fold CV.

Cách chạy:
    python -m src.eval.plot_results --reports_dir reports
"""

from __future__ import annotations

import argparse
import sys
from collections.abc import Sequence
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

ROOT_DIR = Path(__file__).resolve().parents[2]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from configs import Config  # noqa: E402
from src.eval.cv import get_folds  # noqa: E402
from src.eval.wbmae import (  # noqa: E402
    compute_dataset_wbmae,
    compute_full_scores,
    compute_recording_wbmae,
)

BIN_LABELS = [
    "[0-40s)\n(w=10)",
    "[40-90s)\n(w=5)",
    "[90-300s)\n(w=3)",
    "[300-600s]\n(w=1)",
]
BIN_COL_NAMES = ["bin_0_40", "bin_40_90", "bin_90_300", "bin_300_600"]

MODEL_DISPLAY_NAMES = {
    "Median": "T8: Median",
    "Prior-elapsed": "T8: Prior-elapsed",
    "OptConst_WbMAE": "T8: OptConst (Floor)",
    "Ridge_EEG_only": "T10: Ridge (EEG)",
    "Ridge_EEG_plus_elapsed": "T10: Ridge (EEG+t)",
    "T11_SingleWindowCNN": "T11: 1D-CNN (1 win)",
    "LightGBM_EEG_only": "T10: LightGBM (EEG)",
    "LightGBM_EEG_plus_elapsed": "T10: LightGBM (EEG+t)",
    "T12_CNNCausalGRU_EEG_only": "T12: CNN+GRU (EEG)",
    "T12_CNNCausalGRU_aux": "T12: CNN+GRU (aux)",
    "Ensemble_T12_plus_LightGBM": "Ensemble: T12 + LGBM",
}

MODEL_PLOT_COLORS = {
    "Ridge_EEG_plus_elapsed": "#64748b",
    "T11_SingleWindowCNN": "#9333ea",
    "LightGBM_EEG_only": "#f59e0b",
    "LightGBM_EEG_plus_elapsed": "#ea580c",
    "T12_CNNCausalGRU_EEG_only": "#0891b2",
    "T12_CNNCausalGRU_aux": "#2563eb",
    "Ensemble_T12_plus_LightGBM": "#16a34a",
}


def _display_name(variant: str) -> str:
    return MODEL_DISPLAY_NAMES.get(variant, variant)


# ------------------------------------------------------------------------------
# 1. Tổng hợp bảng xếp hạng từ tất cả reports/*_scores.csv
# ------------------------------------------------------------------------------
def load_all_scores(reports_dir: Path) -> pd.DataFrame:
    """Gom toàn bộ `*_scores.csv` trong `reports_dir` và loại trùng theo `(model_variant, eval_mode)`."""
    score_files = sorted(reports_dir.glob("*_scores.csv"))
    # Đọc file từng mô hình trước, `baseline_all_scores.csv` sau để luôn ưu tiên số liệu riêng mới nhất;
    # bỏ qua `ensemble_oof_scores.csv` để script chạy lặp lại được nhiều lần không sinh trùng.
    individual_files = [
        p
        for p in score_files
        if p.name not in {"baseline_all_scores.csv", "ensemble_oof_scores.csv"}
    ]
    ordered_files = individual_files + [
        p for p in score_files if p.name == "baseline_all_scores.csv"
    ]

    frames: list[pd.DataFrame] = []
    for path in ordered_files:
        df = pd.read_csv(path)
        if {"model_variant", "eval_mode", "test/wbmae"}.issubset(df.columns):
            df = df.copy()
            df["source_file"] = path.name
            frames.append(df)

    if not frames:
        raise FileNotFoundError(f"Không tìm thấy file `*_scores.csv` hợp lệ nào trong {reports_dir}")

    combined = pd.concat(frames, ignore_index=True)
    combined = combined.drop_duplicates(subset=["model_variant", "eval_mode"], keep="first")

    mode_rank = {"5fold_group_cv_unseen": 0, "official_test_seen": 1}
    combined["_mode_rank"] = combined["eval_mode"].map(lambda m: mode_rank.get(str(m), 99))
    combined = (
        combined.sort_values(["_mode_rank", "test/wbmae"], ascending=[True, True])
        .drop(columns=["_mode_rank"])
        .reset_index(drop=True)
    )
    return combined


def build_leaderboard(
    scores_df: pd.DataFrame,
    out_csv: Path,
    extra_rows: Sequence[dict] | None = None,
) -> pd.DataFrame:
    """Lưu bảng tổng kết `final_leaderboard.csv` sắp theo chế độ đánh giá và W-bMAE tăng dần."""
    df = scores_df.copy()
    if extra_rows:
        df = pd.concat([df, pd.DataFrame(list(extra_rows))], ignore_index=True)
        df = df.drop_duplicates(subset=["model_variant", "eval_mode"], keep="last")

    mode_rank = {"5fold_group_cv_unseen": 0, "official_test_seen": 1}
    df["_mode_rank"] = df["eval_mode"].map(lambda m: mode_rank.get(str(m), 99))
    df = (
        df.sort_values(["_mode_rank", "test/wbmae"], ascending=[True, True])
        .drop(columns=["_mode_rank"])
        .reset_index(drop=True)
    )

    out_csv.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_csv, index=False)
    return df


# ------------------------------------------------------------------------------
# 2. Biểu đồ 1 — So sánh W-bMAE tất cả mô hình (Toàn cảnh + Phóng to 0-70s)
# ------------------------------------------------------------------------------
def plot_model_comparison(leaderboard_df: pd.DataFrame, out_path: Path) -> Path:
    """Vẽ biểu đồ 2 khung so sánh W-bMAE (5-Fold Unseen ± Std & Official Test Seen)."""
    unseen = leaderboard_df[leaderboard_df["eval_mode"] == "5fold_group_cv_unseen"].copy()
    seen = leaderboard_df[leaderboard_df["eval_mode"] == "official_test_seen"].copy()
    if unseen.empty:
        raise ValueError("Bảng điểm không có dòng nào thuộc `5fold_group_cv_unseen`.")

    seen_map = dict(zip(seen["model_variant"], seen["test/wbmae"], strict=True))
    unseen = unseen.sort_values("test/wbmae", ascending=False).reset_index(drop=True)

    # Khung phóng to: các mô hình mạnh (loại 2 mốc sàn > 100s để thấy rõ khoảng cách 44s..62s)
    zoom = unseen[unseen["test/wbmae"] <= 100.0].reset_index(drop=True)
    if zoom.empty:
        zoom = unseen.copy()

    fig, (ax_all, ax_zoom) = plt.subplots(
        1, 2, figsize=(14.5, max(5.2, 0.58 * len(unseen) + 1.5)), gridspec_kw={"width_ratios": [1.0, 1.35]}
    )

    # --- Panel trái: Toàn cảnh mọi mô hình (Unseen W-bMAE) ---
    y_all = np.arange(len(unseen))
    vals_all = unseen["test/wbmae"].to_numpy(dtype=np.float64)
    labels_all = [_display_name(v) for v in unseen["model_variant"]]
    best_idx = int(np.argmin(vals_all))
    colors_all = [
        "#2563eb" if i == best_idx else ("#94a3b8" if vals_all[i] > 100 else "#60a5fa")
        for i in range(len(unseen))
    ]
    ax_all.barh(y_all, vals_all, color=colors_all, height=0.62, edgecolor="#1e293b", linewidth=0.5)
    ax_all.set_yticks(y_all)
    ax_all.set_yticklabels(labels_all, fontsize=9)
    ax_all.set_xlabel("5-Fold Unseen W-bMAE (s, lower is better)")
    ax_all.set_title("(a) Full Progression: T8 -> T12", fontsize=11, fontweight="bold")
    ax_all.set_xlim(0, max(float(np.max(vals_all)), 1.0) * 1.20)
    ax_all.grid(axis="x", linestyle="--", alpha=0.35)
    for idx, val in enumerate(vals_all):
        ax_all.text(val + max(float(np.max(vals_all)), 1.0) * 0.015, idx, f"{val:.1f}s", va="center", fontsize=8.5)

    # --- Panel phải: Phóng to 0-70s (Unseen ± Std vs Official Test Seen) ---
    y_z = np.arange(len(zoom))
    h = 0.36
    u_vals = zoom["test/wbmae"].to_numpy(dtype=np.float64)
    u_stds = (
        zoom["fold_wbmae_std"].fillna(0.0).to_numpy(dtype=np.float64)
        if "fold_wbmae_std" in zoom.columns
        else np.zeros_like(u_vals)
    )
    s_vals = np.array([seen_map.get(v, np.nan) for v in zoom["model_variant"]], dtype=np.float64)
    z_labels = [_display_name(v) for v in zoom["model_variant"]]

    ax_zoom.barh(
        y_z + h / 2,
        u_vals,
        height=h,
        xerr=u_stds,
        capsize=3,
        color="#2563eb",
        edgecolor="#1e3a8a",
        linewidth=0.5,
        label="5-Fold Unseen (Mean ± Std)",
    )
    has_seen = np.isfinite(s_vals)
    if np.any(has_seen):
        ax_zoom.barh(
            y_z[has_seen] - h / 2,
            s_vals[has_seen],
            height=h,
            color="#f97316",
            edgecolor="#9a3412",
            linewidth=0.5,
            alpha=0.9,
            label="Official Test Seen (40 recordings)",
        )

    # Đường tham chiếu mốc hằng số tối ưu OptConst_WbMAE
    opt_rows = zoom[zoom["model_variant"] == "OptConst_WbMAE"]
    if not opt_rows.empty:
        floor_val = float(opt_rows["test/wbmae"].iloc[0])
        ax_zoom.axvline(
            floor_val,
            color="#dc2626",
            linestyle="--",
            linewidth=1.3,
            label=f"Optimal Constant Floor ({floor_val:.2f}s)",
        )

    x_max = max(np.nanmax(u_vals + u_stds), np.nanmax(s_vals) if np.any(has_seen) else 0.0)
    ax_zoom.set_yticks(y_z)
    ax_zoom.set_yticklabels(z_labels, fontsize=9)
    ax_zoom.set_xlabel("W-bMAE (s, lower is better)")
    ax_zoom.set_title("(b) Detailed Comparison (Unseen vs. Seen)", fontsize=11, fontweight="bold")
    ax_zoom.set_xlim(0, x_max * 1.24)
    ax_zoom.grid(axis="x", linestyle="--", alpha=0.35)
    ax_zoom.legend(loc="lower right", fontsize=8.5, framealpha=0.92)

    for idx, (uv, us, sv) in enumerate(zip(u_vals, u_stds, s_vals, strict=True)):
        u_txt = f"{uv:.2f} ± {us:.2f}" if us > 0 else f"{uv:.2f}"
        ax_zoom.text(uv + us + x_max * 0.015, idx + h / 2, u_txt, va="center", fontsize=8.2, color="#1e3a8a")
        if np.isfinite(sv):
            ax_zoom.text(sv + x_max * 0.015, idx - h / 2, f"{sv:.2f}", va="center", fontsize=8.2, color="#9a3412")

    fig.suptitle(
        "Sleep Onset Prediction Model Comparison (W-bMAE 10/5/3/1)",
        fontsize=12.5,
        fontweight="bold",
    )
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=180)
    plt.close(fig)
    return out_path


# ------------------------------------------------------------------------------
# 3. Nạp & chuẩn hóa các file dự đoán OOF (T10, T11, T12_EEG_only, T12_aux)
# ------------------------------------------------------------------------------
def _normalize_dl_oof(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path)
    out = df.copy()
    if "rec_id" not in out.columns and "recording_id" in out.columns:
        out["rec_id"] = out["recording_id"]
    if "window_idx" not in out.columns:
        out["window_idx"] = np.rint(out["elapsed_time"].to_numpy(dtype=np.float64) / Config.WINDOW_SEC).astype(int) - 1
    out["y"] = out["y"].astype(np.float64)
    out["y_pred"] = np.clip(out["y_pred"].astype(np.float64), 0.0, float(Config.TARGET_CAP_SEC))
    out["elapsed_time"] = out["elapsed_time"].astype(np.float64)
    return out[["rec_id", "window_idx", "elapsed_time", "y", "y_pred"]].reset_index(drop=True)


def load_oof_predictions(
    reports_dir: Path,
    t12_eeg_oof: Path | None = None,
) -> dict[str, pd.DataFrame]:
    """Đọc các file `*_oof_predictions.csv` hiện có và chuẩn hóa về cùng schema."""
    oofs: dict[str, pd.DataFrame] = {}

    t10_path = reports_dir / "t10_oof_predictions.csv"
    if t10_path.is_file():
        df10 = pd.read_csv(t10_path)
        rec_col = "recording_id" if "recording_id" in df10.columns else "rec_id"
        base = pd.DataFrame(
            {
                "rec_id": df10[rec_col].astype(str),
                "elapsed_time": df10["elapsed_time"].astype(np.float64),
                "window_idx": np.rint(
                    df10["elapsed_time"].to_numpy(dtype=np.float64) / Config.WINDOW_SEC
                ).astype(int)
                - 1,
                "y": df10["y"].astype(np.float64),
            }
        )
        if "participant_id" in df10.columns:
            base["participant_id"] = df10["participant_id"].astype(str)

        for variant in ("Ridge_EEG_plus_elapsed", "LightGBM_EEG_only", "LightGBM_EEG_plus_elapsed"):
            col = f"pred_{variant}"
            if col in df10.columns:
                sub = base.copy()
                sub["y_pred"] = np.clip(df10[col].to_numpy(dtype=np.float64), 0.0, float(Config.TARGET_CAP_SEC))
                oofs[variant] = sub

    t11_path = reports_dir / "t11_oof_predictions.csv"
    if t11_path.is_file():
        oofs["T11_SingleWindowCNN"] = _normalize_dl_oof(t11_path)

    eeg_candidates = [
        t12_eeg_oof,
        reports_dir / "t12_eeg_only_oof_predictions.csv",
        reports_dir.resolve().parent / "outputs" / "t12_no_aux" / "t12_oof_predictions.csv",
    ]
    for cand in eeg_candidates:
        if cand is not None and Path(cand).is_file():
            oofs["T12_CNNCausalGRU_EEG_only"] = _normalize_dl_oof(Path(cand))
            break

    t12_path = reports_dir / "t12_oof_predictions.csv"
    if t12_path.is_file():
        oofs["T12_CNNCausalGRU_aux"] = _normalize_dl_oof(t12_path)

    return oofs


# ------------------------------------------------------------------------------
# 4. Biểu đồ 2 — Đường cong Predicted vs. True trên 4 buổi ngủ tiêu biểu
# ------------------------------------------------------------------------------
def _select_representative_recordings(
    ref_oof: pd.DataFrame,
    requested_ids: Sequence[str] | None = None,
) -> list[str]:
    """Chọn 4 buổi ngủ đa dạng (tốt, ngắn, dài, khó) để vẽ minh họa trực quan."""
    if requested_ids:
        avail = set(ref_oof["rec_id"].unique())
        picked = [rid for rid in requested_ids if rid in avail]
        if picked:
            return picked[:4]

    stats = []
    for rid, grp in ref_oof.groupby("rec_id", sort=False):
        y = grp["y"].to_numpy(dtype=np.float64)
        p = grp["y_pred"].to_numpy(dtype=np.float64)
        stats.append(
            {
                "rec_id": str(rid),
                "n_win": len(y),
                "wbmae": float(compute_recording_wbmae(y, p)),
            }
        )
    st_df = pd.DataFrame(stats).dropna(subset=["wbmae"]).reset_index(drop=True)
    if len(st_df) <= 4:
        return st_df["rec_id"].tolist()

    chosen: list[str] = []

    def _pick_nearest(df_sub: pd.DataFrame, col: str, q: float) -> None:
        pool = df_sub[~df_sub["rec_id"].isin(chosen)]
        if pool.empty:
            return
        target = float(pool[col].quantile(q))
        idx = (pool[col] - target).abs().idxmin()
        chosen.append(str(pool.loc[idx, "rec_id"]))

    # 1. Bản ghi điển hình dự đoán tốt (p15 W-bMAE trong nhóm độ dài trung bình)
    mid_len = st_df[(st_df["n_win"] >= st_df["n_win"].quantile(0.25)) & (st_df["n_win"] <= st_df["n_win"].quantile(0.8))]
    _pick_nearest(mid_len if not mid_len.empty else st_df, "wbmae", 0.15)
    # 2. Bản ghi ngủ nhanh (p20 độ dài)
    _pick_nearest(st_df, "n_win", 0.20)
    # 3. Bản ghi nằm lâu mới ngủ (p85 độ dài)
    _pick_nearest(st_df, "n_win", 0.85)
    # 4. Bản ghi khó (p85 W-bMAE — trung thực chỉ ra trường hợp sai số cao)
    _pick_nearest(st_df, "wbmae", 0.85)

    for rid in st_df["rec_id"]:
        if len(chosen) >= 4:
            break
        if rid not in chosen:
            chosen.append(rid)
    return chosen[:4]


def plot_oof_countdown_curves(
    oofs: dict[str, pd.DataFrame],
    out_path: Path,
    rec_ids: Sequence[str] | None = None,
) -> Path:
    """Vẽ lưới 2×2 đường cong `Predicted vs. True` theo thời gian cho 4 buổi ngủ OOF."""
    ref_key = (
        "T12_CNNCausalGRU_aux"
        if "T12_CNNCausalGRU_aux" in oofs
        else next(iter(oofs.keys()))
    )
    selected = _select_representative_recordings(oofs[ref_key], requested_ids=rec_ids)

    n_plots = len(selected)
    nrows = 1 if n_plots <= 2 else 2
    ncols = 1 if n_plots == 1 else 2
    fig, axes = plt.subplots(nrows, ncols, figsize=(13.2, 4.4 * nrows), squeeze=False)
    flat_axes = axes.ravel()

    plot_order = [
        ("T11_SingleWindowCNN", ":", 1.4),
        ("LightGBM_EEG_plus_elapsed", "--", 1.7),
        ("T12_CNNCausalGRU_EEG_only", "-.", 1.6),
        ("T12_CNNCausalGRU_aux", "-", 2.1),
        ("Ensemble_T12_plus_LightGBM", "-", 2.0),
    ]
    active_models = [(m, ls, lw) for m, ls, lw in plot_order if m in oofs]
    if not active_models:
        active_models = [(ref_key, "-", 2.0)]

    for ax_idx, rid in enumerate(selected):
        ax = flat_axes[ax_idx]
        ref_grp = oofs[ref_key]
        ref_rec = ref_grp[ref_grp["rec_id"] == rid].sort_values("window_idx")
        t_arr = ref_rec["elapsed_time"].to_numpy(dtype=np.float64)
        y_true = ref_rec["y"].to_numpy(dtype=np.float64)

        ax.axhspan(0, 40, color="#ef4444", alpha=0.08)
        ax.axhspan(40, 90, color="#f97316", alpha=0.06)
        ax.plot(t_arr, y_true, color="#0f172a", linewidth=2.3, label="Ground Truth (y_true)")

        title_scores = []
        for model_name, ls, lw in active_models:
            grp = oofs[model_name]
            sub = grp[grp["rec_id"] == rid].sort_values("window_idx")
            if sub.empty:
                continue
            yp = sub["y_pred"].to_numpy(dtype=np.float64)
            yt = sub["y"].to_numpy(dtype=np.float64)
            wb = compute_recording_wbmae(yt, yp)
            short_lbl = _display_name(model_name)
            ax.plot(
                sub["elapsed_time"].to_numpy(dtype=np.float64),
                yp,
                linestyle=ls,
                linewidth=lw,
                color=MODEL_PLOT_COLORS.get(model_name, "#2563eb"),
                label=f"{short_lbl} ({wb:.1f}s)",
            )
            if model_name in {"T12_CNNCausalGRU_aux", "LightGBM_EEG_plus_elapsed"}:
                tag = "T12" if "T12" in model_name else "LGBM"
                title_scores.append(f"{tag}={wb:.1f}s")

        n2_est = float(t_arr[-1] + y_true[-1]) if len(t_arr) else 0.0
        score_str = f" | {', '.join(title_scores)}" if title_scores else ""
        ax.set_title(f"{rid} (N2 ≈ {n2_est:.0f}s){score_str}", fontsize=10, fontweight="bold")
        ax.set_xlabel("Elapsed Time (s)")
        ax.set_ylabel("Remaining Time to N2 (s)")
        ax.set_ylim(-15, Config.TARGET_CAP_SEC + 25)
        ax.grid(True, linestyle="--", alpha=0.35)
        ax.legend(loc="upper right", fontsize=8, framealpha=0.9)

    for extra_ax in flat_axes[n_plots:]:
        extra_ax.axis("off")

    fig.suptitle(
        "Predicted vs. True Time-to-N2 Countdown Curves (OOF — 5-Fold Unseen Sleepers)",
        fontsize=12.5,
        fontweight="bold",
    )
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=180)
    plt.close(fig)
    return out_path


# ------------------------------------------------------------------------------
# 5. Biểu đồ 3 — Phân tích MAE & đóng góp trọng số theo 4 bin W-bMAE
# ------------------------------------------------------------------------------
def compute_bin_mae_summary(oofs: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Tính MAE trung bình theo từng bin (đúng công thức trung bình theo bản ghi của W-bMAE)."""
    rows = []
    weights = np.asarray(Config.BIN_WEIGHTS, dtype=np.float64)
    w_sum = float(weights.sum())

    for model_name, df in oofs.items():
        per_bin_rec_maes: list[list[float]] = [[] for _ in Config.BINS]
        yt_dict: dict[str, np.ndarray] = {}
        yp_dict: dict[str, np.ndarray] = {}

        for rid, grp in df.groupby("rec_id", sort=False):
            yt = grp["y"].to_numpy(dtype=np.float64)
            yp = np.clip(grp["y_pred"].to_numpy(dtype=np.float64), 0.0, float(Config.TARGET_CAP_SEC))
            yt_dict[str(rid)] = yt
            yp_dict[str(rid)] = yp

            for b_idx, (lo, hi) in enumerate(Config.BINS):
                mask = (
                    (yt >= lo) & (yt <= hi)
                    if b_idx == len(Config.BINS) - 1
                    else (yt >= lo) & (yt < hi)
                )
                if np.any(mask):
                    per_bin_rec_maes[b_idx].append(float(np.mean(np.abs(yp[mask] - yt[mask]))))

        wbmae, _ = compute_dataset_wbmae(yt_dict, yp_dict)
        bmae, _ = compute_dataset_wbmae(yt_dict, yp_dict, weights=[1.0, 1.0, 1.0, 1.0])

        row: dict[str, object] = {
            "model_variant": model_name,
            "display_name": _display_name(model_name),
            "wbmae": wbmae,
            "bmae": bmae,
        }
        for b_idx, col_name in enumerate(BIN_COL_NAMES):
            mean_mae = float(np.mean(per_bin_rec_maes[b_idx])) if per_bin_rec_maes[b_idx] else np.nan
            row[f"{col_name}_mae"] = mean_mae
            row[f"{col_name}_weighted_contrib"] = (
                float(weights[b_idx] * mean_mae / w_sum) if np.isfinite(mean_mae) else np.nan
            )
        rows.append(row)

    return pd.DataFrame(rows).sort_values("wbmae", ascending=True).reset_index(drop=True)


def plot_bin_mae_analysis(bin_df: pd.DataFrame, out_path: Path) -> Path:
    """Vẽ 2 biểu đồ: (a) MAE theo 4 bin mục tiêu; (b) đóng góp trọng số từng bin vào W-bMAE."""
    df = bin_df.sort_values("wbmae", ascending=False).reset_index(drop=True)
    n_models = len(df)

    fig, (ax_bins, ax_contrib) = plt.subplots(1, 2, figsize=(14.2, 5.6), gridspec_kw={"width_ratios": [1.3, 1.0]})

    # --- Panel trái: Grouped bar MAE cho 4 bin ---
    x = np.arange(len(Config.BINS))
    width = min(0.8 / max(n_models, 1), 0.18)
    offsets = (np.arange(n_models) - (n_models - 1) / 2.0) * width

    for idx, row in df.iterrows():
        m_name = str(row["model_variant"])
        vals = [float(row[f"{c}_mae"]) for c in BIN_COL_NAMES]
        color = MODEL_PLOT_COLORS.get(m_name, f"C{idx}")
        bars = ax_bins.bar(
            x + offsets[idx],
            vals,
            width=width * 0.92,
            label=f"{row['display_name']} ({row['wbmae']:.2f}s)",
            color=color,
            edgecolor="#1e293b",
            linewidth=0.4,
        )
        # Ghi số trên cột bin 0-40s & 40-90s cho dễ đọc khi thuyết trình
        for b_i in (0, 1):
            v = vals[b_i]
            if np.isfinite(v):
                ax_bins.text(
                    bars[b_i].get_x() + bars[b_i].get_width() / 2.0,
                    v + 3.0,
                    f"{v:.0f}",
                    ha="center",
                    va="bottom",
                    fontsize=7.2,
                    rotation=90 if n_models >= 5 else 0,
                )

    ax_bins.set_xticks(x)
    ax_bins.set_xticklabels(BIN_LABELS, fontsize=9)
    ax_bins.set_ylabel("Mean Recording-Level MAE (s)")
    ax_bins.set_title("(a) MAE Across Target Time-to-N2 Bins", fontsize=11, fontweight="bold")
    ax_bins.set_ylim(0, ax_bins.get_ylim()[1] * 1.14)
    ax_bins.grid(axis="y", linestyle="--", alpha=0.35)
    ax_bins.legend(loc="upper left", fontsize=8, framealpha=0.92)

    # --- Panel phải: Đóng góp trọng số (w_k * MAE_k / 19) vào tổng W-bMAE ---
    y_pos = np.arange(n_models)
    bin_colors = ["#ef4444", "#f97316", "#eab308", "#3b82f6"]
    left = np.zeros(n_models, dtype=np.float64)
    for b_idx, (col_name, b_lbl, b_col) in enumerate(
        zip(BIN_COL_NAMES, ["[0-40s) w=10", "[40-90s) w=5", "[90-300s) w=3", "[300-600s] w=1"], bin_colors, strict=True)
    ):
        contrib = df[f"{col_name}_weighted_contrib"].fillna(0.0).to_numpy(dtype=np.float64)
        ax_contrib.barh(
            y_pos,
            contrib,
            left=left,
            height=0.58,
            color=b_col,
            alpha=0.88,
            edgecolor="#ffffff",
            linewidth=0.6,
            label=b_lbl,
        )
        for m_idx, c_val in enumerate(contrib):
            if c_val >= 4.0:
                ax_contrib.text(
                    left[m_idx] + c_val / 2.0,
                    m_idx,
                    f"{c_val:.1f}",
                    ha="center",
                    va="center",
                    fontsize=8,
                    color="#ffffff" if b_idx in (0, 3) else "#0f172a",
                    fontweight="bold",
                )
        left += contrib

    max_left = max(float(np.max(left)), 1.0)
    ax_contrib.set_yticks(y_pos)
    ax_contrib.set_yticklabels(df["display_name"].tolist(), fontsize=9)
    ax_contrib.set_xlabel("Weighted Contribution to W-bMAE (s)")
    ax_contrib.set_title("(b) Weighted Bin Contribution Breakdown", fontsize=11, fontweight="bold")
    ax_contrib.set_xlim(0, max_left * 1.28)
    ax_contrib.grid(axis="x", linestyle="--", alpha=0.35)
    ax_contrib.legend(loc="lower right", fontsize=8, framealpha=0.92)
    for m_idx, tot in enumerate(df["wbmae"].to_numpy(dtype=np.float64)):
        ax_contrib.text(left[m_idx] + max_left * 0.015, m_idx, f"W-bMAE={tot:.2f}s", va="center", fontsize=8.3)

    fig.suptitle(
        "Error Analysis Across the 4 W-bMAE Target Bins (OOF — 5-Fold Unseen)",
        fontsize=12.5,
        fontweight="bold",
    )
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=180)
    plt.close(fig)
    return out_path


# ------------------------------------------------------------------------------
# 6. Thử nghiệm Blend OOF (T12_CNNCausalGRU_aux + LightGBM_EEG_plus_elapsed)
# ------------------------------------------------------------------------------
def _resolve_rec_folds(
    aligned_df: pd.DataFrame,
    labels_csv: Path | None = None,
) -> dict[str, int]:
    """Lấy ánh xạ `rec_id -> fold` (ưu tiên `labels.csv`, fallback sang `src.eval.cv.get_folds`)."""
    candidates = [
        labels_csv,
        ROOT_DIR / "data" / "processed" / "labels.csv",
        Path(Config.PROCESSED_DIR) / "labels.csv",
    ]
    rec_ids = set(aligned_df["rec_id"].unique())
    for cand in candidates:
        if cand is None or not Path(cand).is_file():
            continue
        lab = pd.read_csv(cand)
        if {"rec_id", "fold"}.issubset(lab.columns):
            sub = lab[lab["rec_id"].isin(rec_ids)].dropna(subset=["fold"])
            if len(sub) == len(rec_ids):
                return dict(zip(sub["rec_id"].astype(str), sub["fold"].astype(int), strict=True))

    rec_meta = aligned_df.drop_duplicates(subset=["rec_id"]).reset_index(drop=True)
    if "participant_id" not in rec_meta.columns:
        rec_meta["participant_id"] = rec_meta["rec_id"].astype(str).str.split("_").str[0]
    n_splits = min(Config.N_FOLDS, int(rec_meta["participant_id"].nunique()))
    if n_splits < 2:
        return {str(rid): 0 for rid in rec_meta["rec_id"]}
    folds = get_folds(rec_meta, groups=rec_meta["participant_id"], n_splits=n_splits, sync_with_labels=False)
    mapping: dict[str, int] = {}
    for fold_idx, (_, va_idx) in enumerate(folds):
        for rid in rec_meta.iloc[va_idx]["rec_id"]:
            mapping[str(rid)] = fold_idx
    return mapping


def evaluate_oof_ensemble(
    t12_oof: pd.DataFrame,
    lgbm_oof: pd.DataFrame,
    labels_csv: Path | None = None,
    alphas: Sequence[float] | None = None,
) -> dict:
    """Thử nghiệm trộn tuyến tính `alpha * T12 + (1 - alpha) * LightGBM` kèm Nested 5-Fold CV."""
    merged = pd.merge(
        t12_oof[["rec_id", "window_idx", "elapsed_time", "y", "y_pred"]].rename(
            columns={"y_pred": "pred_t12", "y": "y_t12"}
        ),
        lgbm_oof[
            [c for c in ("rec_id", "window_idx", "participant_id", "y", "y_pred") if c in lgbm_oof.columns]
        ].rename(columns={"y_pred": "pred_lgbm", "y": "y_lgbm"}),
        on=["rec_id", "window_idx"],
        how="inner",
    )
    if merged.empty:
        raise ValueError("Không ghép được dòng chung nào giữa OOF của T12 và LightGBM.")
    if float((merged["y_t12"] - merged["y_lgbm"]).abs().max()) > 1e-2:
        raise ValueError("Nhãn `y` giữa T12 OOF và LightGBM OOF không khớp nhau.")

    merged["y"] = merged["y_t12"]
    grid = np.linspace(0.0, 1.0, 21) if alphas is None else np.asarray(alphas, dtype=np.float64)

    # Gom sẵn theo rec_id để quét nhanh toàn lưới alpha
    rec_groups = {
        str(rid): (
            grp["y"].to_numpy(dtype=np.float64),
            grp["pred_t12"].to_numpy(dtype=np.float64),
            grp["pred_lgbm"].to_numpy(dtype=np.float64),
        )
        for rid, grp in merged.groupby("rec_id", sort=False)
    }

    def _wbmae_for_subset(rids: Sequence[str], alpha: float) -> float:
        scores = [
            compute_recording_wbmae(
                rec_groups[r][0],
                np.clip(alpha * rec_groups[r][1] + (1.0 - alpha) * rec_groups[r][2], 0.0, Config.TARGET_CAP_SEC),
            )
            for r in rids
        ]
        return float(np.nanmean(scores))

    all_rids = list(rec_groups.keys())
    grid_rows = []
    for a in grid:
        grid_rows.append({"alpha_t12": float(a), "wbmae": _wbmae_for_subset(all_rids, float(a))})
    grid_df = pd.DataFrame(grid_rows)
    best_global_row = grid_df.loc[grid_df["wbmae"].idxmin()]
    best_alpha_global = float(best_global_row["alpha_t12"])
    best_wbmae_global = float(best_global_row["wbmae"])

    # Kiểm chứng chống rò rỉ tham số alpha bằng Nested 5-Fold CV theo participant
    rec_to_fold = _resolve_rec_folds(merged, labels_csv=labels_csv)
    unique_folds = sorted(set(rec_to_fold.values()))

    nested_true: dict[str, np.ndarray] = {}
    nested_pred: dict[str, np.ndarray] = {}
    fold_alphas: list[float] = []
    fold_wbmaes: list[float] = []

    if len(unique_folds) >= 2:
        for f in unique_folds:
            tr_rids = [r for r in all_rids if rec_to_fold[r] != f]
            va_rids = [r for r in all_rids if rec_to_fold[r] == f]
            best_a = min(grid, key=lambda a: _wbmae_for_subset(tr_rids, float(a)))
            fold_alphas.append(float(best_a))

            yt_f: dict[str, np.ndarray] = {}
            yp_f: dict[str, np.ndarray] = {}
            for r in va_rids:
                yt, pt, pl = rec_groups[r]
                yp = np.clip(float(best_a) * pt + (1.0 - float(best_a)) * pl, 0.0, float(Config.TARGET_CAP_SEC))
                yt_f[r] = yt
                yp_f[r] = yp
                nested_true[r] = yt
                nested_pred[r] = yp
            f_score, _ = compute_dataset_wbmae(yt_f, yp_f)
            fold_wbmaes.append(f_score)
    else:
        fold_alphas.append(best_alpha_global)
        for r in all_rids:
            yt, pt, pl = rec_groups[r]
            nested_true[r] = yt
            nested_pred[r] = np.clip(
                best_alpha_global * pt + (1.0 - best_alpha_global) * pl, 0.0, float(Config.TARGET_CAP_SEC)
            )
        f_score, _ = compute_dataset_wbmae(nested_true, nested_pred)
        fold_wbmaes.append(f_score)

    score_row = compute_full_scores(
        nested_true,
        nested_pred,
        brain_model_name="ensemble_t12_lgbm",
        model_variant="Ensemble_T12_plus_LightGBM",
        loss_name=f"{{'name': 'LinearBlend', 'nested_alpha_mean': {float(np.mean(fold_alphas)):.3f}}}",
        n_total_params=170433 + 3750,
        n_trainable_params=170433 + 3750,
        training_time_s=0.0,
        seed=Config.SEED,
        eval_mode="5fold_group_cv_unseen",
    )
    score_row["fold_wbmae_mean"] = float(np.mean(fold_wbmaes))
    score_row["fold_wbmae_std"] = float(np.std(fold_wbmaes, ddof=1)) if len(fold_wbmaes) > 1 else 0.0
    score_row["source_file"] = "ensemble_oof_scores.csv"

    # Tạo DataFrame OOF của ensemble (dùng dự đoán Nested CV trung thực)
    rec_to_alpha = {
        r: (
            fold_alphas[unique_folds.index(rec_to_fold[r])]
            if len(unique_folds) >= 2
            else best_alpha_global
        )
        for r in all_rids
    }
    alpha_vec = merged["rec_id"].map(rec_to_alpha).to_numpy(dtype=np.float64)
    ens_oof_df = pd.DataFrame(
        {
            "rec_id": merged["rec_id"],
            "window_idx": merged["window_idx"],
            "elapsed_time": merged["elapsed_time"],
            "y": merged["y"],
            "y_pred": np.clip(
                alpha_vec * merged["pred_t12"].to_numpy(dtype=np.float64)
                + (1.0 - alpha_vec) * merged["pred_lgbm"].to_numpy(dtype=np.float64),
                0.0,
                float(Config.TARGET_CAP_SEC),
            ),
        }
    )

    t12_only_wbmae = _wbmae_for_subset(all_rids, 1.0)
    lgbm_only_wbmae = _wbmae_for_subset(all_rids, 0.0)

    return {
        "n_recordings": len(all_rids),
        "n_windows": len(merged),
        "t12_wbmae": t12_only_wbmae,
        "lgbm_wbmae": lgbm_only_wbmae,
        "best_alpha_global": best_alpha_global,
        "best_wbmae_global": best_wbmae_global,
        "nested_alphas": fold_alphas,
        "nested_wbmae": float(score_row["test/wbmae"]),
        "nested_std": float(score_row["fold_wbmae_std"]),
        "delta_vs_t12": float(score_row["test/wbmae"]) - t12_only_wbmae,
        "grid_df": grid_df,
        "score_row": score_row,
        "oof_df": ens_oof_df,
    }


def plot_ensemble_blend(ens_result: dict, out_path: Path) -> Path:
    """Vẽ đường cong W-bMAE theo trọng số alpha pha trộn giữa T12 và LightGBM."""
    grid_df = ens_result["grid_df"]
    fig, ax = plt.subplots(figsize=(8.4, 4.6))

    ax.plot(
        grid_df["alpha_t12"],
        grid_df["wbmae"],
        marker="o",
        linewidth=2.0,
        color="#2563eb",
        label="OOF Blend W-bMAE (α·T12 + (1−α)·LightGBM)",
    )
    ax.axhline(
        ens_result["t12_wbmae"],
        color="#0891b2",
        linestyle="--",
        linewidth=1.2,
        label=f"T12 Only (α=1.0): {ens_result['t12_wbmae']:.2f}s",
    )
    ax.axhline(
        ens_result["lgbm_wbmae"],
        color="#ea580c",
        linestyle=":",
        linewidth=1.3,
        label=f"LightGBM Only (α=0.0): {ens_result['lgbm_wbmae']:.2f}s",
    )
    ax.scatter(
        [ens_result["best_alpha_global"]],
        [ens_result["best_wbmae_global"]],
        color="#16a34a",
        s=90,
        zorder=5,
        label=(
            f"Optimal α={ens_result['best_alpha_global']:.2f}: {ens_result['best_wbmae_global']:.2f}s "
            f"(Nested CV: {ens_result['nested_wbmae']:.2f} ± {ens_result['nested_std']:.2f}s)"
        ),
    )

    ax.set_xlabel("Weight α on T12 CNN+CausalGRU (1 − α on LightGBM)")
    ax.set_ylabel("5-Fold Unseen W-bMAE (s)")
    ax.set_title("OOF Ensemble Blending: T12 CNN+CausalGRU + LightGBM", fontsize=11.5, fontweight="bold")
    ax.set_xlim(-0.03, 1.03)
    ax.grid(True, linestyle="--", alpha=0.35)
    ax.legend(loc="upper right", fontsize=8.5, framealpha=0.92)
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=180)
    plt.close(fig)
    return out_path


def plot_feature_importance(imp_csv: Path, out_path: Path, top_k: int = 15) -> Path:
    """Vẽ lại biểu đồ Top-K đặc trưng quan trọng (LightGBM) hoàn toàn bằng tiếng Anh từ CSV."""
    imp_df = pd.read_csv(imp_csv).sort_values("importance_mean", ascending=False)
    top = imp_df.head(top_k).iloc[::-1]

    fig, ax = plt.subplots(figsize=(9.2, 5.6))
    ax.barh(
        top["feature"],
        top["importance_mean"],
        xerr=top["importance_std"] if "importance_std" in top.columns else None,
        capsize=3,
        color="#2563eb",
        edgecolor="#1e3a8a",
        linewidth=0.5,
    )
    ax.set_title(
        f"Top {len(top)} Most Important Features (LightGBM — W-bMAE, 5-Fold Mean ± Std)",
        fontsize=11.5,
        fontweight="bold",
    )
    ax.set_xlabel("Mean Feature Importance (Split Count)")
    ax.grid(axis="x", linestyle="--", alpha=0.35)
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=180)
    plt.close(fig)
    return out_path


# ------------------------------------------------------------------------------
# 7. Pipeline tổng hợp chính
# ------------------------------------------------------------------------------
def run_all_reports(
    reports_dir: Path = Path("reports"),
    out_dir: Path | None = None,
    labels_csv: Path | None = None,
    t12_eeg_oof: Path | None = None,
    rec_ids: Sequence[str] | None = None,
) -> dict:
    """Chạy toàn bộ pipeline tổng hợp bảng điểm, phân tích bin, biểu đồ và thử nghiệm Ensemble."""
    out_dir = out_dir or reports_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    scores_df = load_all_scores(reports_dir)
    oofs = load_oof_predictions(reports_dir, t12_eeg_oof=t12_eeg_oof)

    extra_rows: list[dict] = []
    ens_result: dict | None = None
    fig4_path: Path | None = None

    if "T12_CNNCausalGRU_aux" in oofs and "LightGBM_EEG_plus_elapsed" in oofs:
        ens_result = evaluate_oof_ensemble(
            oofs["T12_CNNCausalGRU_aux"],
            oofs["LightGBM_EEG_plus_elapsed"],
            labels_csv=labels_csv,
        )
        oofs["Ensemble_T12_plus_LightGBM"] = ens_result["oof_df"]
        extra_rows.append(ens_result["score_row"])
        pd.DataFrame([ens_result["score_row"]]).to_csv(out_dir / "ensemble_oof_scores.csv", index=False)
        ens_result["grid_df"].to_csv(out_dir / "ensemble_alpha_grid.csv", index=False)
        fig4_path = plot_ensemble_blend(ens_result, out_dir / "fig4_ensemble_blend.png")

    leaderboard_df = build_leaderboard(
        scores_df,
        out_csv=out_dir / "final_leaderboard.csv",
        extra_rows=extra_rows,
    )
    fig1_path = plot_model_comparison(leaderboard_df, out_dir / "fig1_model_comparison.png")

    fig_imp_path: Path | None = None
    imp_csv = reports_dir / "t10_feature_importance.csv"
    if imp_csv.is_file():
        fig_imp_path = plot_feature_importance(imp_csv, out_dir / "t10_feature_importance.png")

    fig2_path: Path | None = None
    fig3_path: Path | None = None
    bin_df: pd.DataFrame | None = None

    if oofs:
        fig2_path = plot_oof_countdown_curves(
            oofs,
            out_path=out_dir / "fig2_oof_countdown_curves.png",
            rec_ids=rec_ids,
        )
        bin_df = compute_bin_mae_summary(oofs)
        bin_df.to_csv(out_dir / "bin_mae_summary.csv", index=False)
        fig3_path = plot_bin_mae_analysis(bin_df, out_dir / "fig3_bin_mae_analysis.png")

    # In tóm tắt gọn gàng ra terminal
    cols_show = [
        "model_variant",
        "eval_mode",
        "test/wbmae",
        "fold_wbmae_std",
        "test/bmae",
        "test/mae",
        "test/pearsonr",
    ]
    cols_show = [c for c in cols_show if c in leaderboard_df.columns]
    print("\n================ FINAL LEADERBOARD (5-FOLD UNSEEN) ================")
    unseen_view = leaderboard_df[leaderboard_df["eval_mode"] == "5fold_group_cv_unseen"][cols_show]
    print(unseen_view.round(2).to_string(index=False))

    seen_view = leaderboard_df[leaderboard_df["eval_mode"] == "official_test_seen"][cols_show]
    if not seen_view.empty:
        print("\n================ OFFICIAL TEST SEEN (40 RECORDINGS) ================")
        print(seen_view.round(2).to_string(index=False))

    if bin_df is not None:
        print("\n================ 4-BIN MAE ANALYSIS (OOF UNSEEN) ================")
        bin_show = ["display_name", "wbmae", "bin_0_40_mae", "bin_40_90_mae", "bin_90_300_mae", "bin_300_600_mae"]
        print(bin_df[bin_show].round(2).to_string(index=False))

    if ens_result is not None:
        mean_a = float(np.mean(ens_result["nested_alphas"]))
        print("\n================ ENSEMBLE EXPERIMENT (T12 + LIGHTGBM) ================")
        print(
            f"T12 solo: {ens_result['t12_wbmae']:.2f}s | "
            f"LightGBM solo: {ens_result['lgbm_wbmae']:.2f}s | "
            f"Nested 5-Fold Ensemble (mean alpha={mean_a:.2f}): "
            f"{ens_result['nested_wbmae']:.2f} ± {ens_result['nested_std']:.2f}s "
            f"(Delta vs T12: {ens_result['delta_vs_t12']:+.2f}s)"
        )

    print(f"\n-> Leaderboard CSV     : {out_dir / 'final_leaderboard.csv'}")
    print(f"-> Figure 1 (Compare)  : {fig1_path}")
    if fig_imp_path is not None:
        print(f"-> Feature Importance  : {fig_imp_path}")
    if fig2_path is not None:
        print(f"-> Figure 2 (Curves)   : {fig2_path}")
        print(f"-> Figure 3 (Bin MAE)  : {fig3_path}")
        print(f"-> Bin MAE CSV         : {out_dir / 'bin_mae_summary.csv'}")
    else:
        print(
            "-> Note: No `*_oof_predictions.csv` found in reports_dir; skipped Figures 2 & 3."
        )
    if fig4_path is not None:
        print(f"-> Figure 4 (Ensemble) : {fig4_path}")

    return {
        "leaderboard": leaderboard_df,
        "bin_summary": bin_df,
        "ensemble": ens_result,
        "fig1": fig1_path,
        "fig2": fig2_path,
        "fig3": fig3_path,
        "fig4": fig4_path,
        "fig_importance": fig_imp_path,
    }


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description="Aggregate leaderboards and generate English report figures for Sleep Onset Prediction."
    )
    parser.add_argument("--reports_dir", type=Path, default=Path("reports"))
    parser.add_argument("--out_dir", type=Path, default=None)
    parser.add_argument(
        "--labels_csv",
        type=Path,
        default=None,
        help="Optional path to `data/processed/labels.csv` to align folds for Nested CV Ensemble.",
    )
    parser.add_argument(
        "--t12_eeg_oof",
        type=Path,
        default=None,
        help="Optional path to T12 --no_aux OOF CSV (auto-discovered in outputs/t12_no_aux/ by default).",
    )
    parser.add_argument(
        "--rec_ids",
        nargs="+",
        default=None,
        help="Optional list of up to 4 rec_ids to plot in Figure 2 (e.g., sub-002_ses-001).",
    )
    args = parser.parse_args(argv)
    run_all_reports(
        reports_dir=args.reports_dir,
        out_dir=args.out_dir,
        labels_csv=args.labels_csv,
        t12_eeg_oof=args.t12_eeg_oof,
        rec_ids=args.rec_ids,
    )


if __name__ == "__main__":
    main()
