"""Tổng hợp ablation T12/T13: bảng điểm, MAE theo bin và đường dự đoán vs thực tế.

Chạy sau khi đã train nhiều cấu hình (mỗi cấu hình dùng một ``--tag`` riêng):

    python -m src.deep_learning.summarize_t13 --reports reports

Đầu ra (trong ``--reports``): ``t13_ablation.csv``, ``t13_bin_mae.csv``,
``t13_bin_mae.png``, ``t13_pred_vs_true.png``.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

BINS = [(0.0, 40.0), (40.0, 90.0), (90.0, 300.0), (300.0, 600.0)]
BIN_LABELS = ["0-40s", "40-90s", "90-300s", "300-600s"]


def _oof_path(reports: Path, stem: str) -> Path:
    name = "t12_oof_predictions.csv" if stem == "t12_cnn_gru" else f"{stem}_oof_predictions.csv"
    return reports / name


def collect_scores(reports: Path) -> pd.DataFrame:
    rows = []
    for f in sorted(reports.glob("t12_*_scores.csv")):
        df = pd.read_csv(f)
        stem = f.name[: -len("_scores.csv")]
        for _, r in df.iterrows():
            rows.append(
                dict(
                    run=stem,
                    model_variant=r["model_variant"],
                    eval_mode=r["eval_mode"],
                    wbmae=r["test/wbmae"],
                    fold_std=r.get("fold_wbmae_std", np.nan),
                    bmae=r["test/bmae"],
                    mae=r["test/mae"],
                    pearsonr=r["test/pearsonr"],
                    loss=r.get("loss", ""),
                )
            )
    return pd.DataFrame(rows)


def bin_mae(oof: pd.DataFrame) -> list[float]:
    out = []
    for i, (lo, hi) in enumerate(BINS):
        last = i == len(BINS) - 1
        m = (oof["y"] >= lo) & ((oof["y"] <= hi) if last else (oof["y"] < hi))
        out.append(
            float((oof.loc[m, "y_pred"] - oof.loc[m, "y"]).abs().mean()) if m.any() else np.nan
        )
    return out


def main(argv=None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--reports", type=Path, default=Path("reports"))
    ap.add_argument("--n_examples", type=int, default=4)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args(argv)
    rep = args.reports

    scores = collect_scores(rep)
    if scores.empty:
        raise SystemExit(f"Không thấy file t12_*_scores.csv trong {rep}")
    unseen = scores[scores["eval_mode"] == "5fold_group_cv_unseen"].sort_values("wbmae")
    unseen.to_csv(rep / "t13_ablation.csv", index=False)
    print("\n=== ABLATION (5-fold người lạ, W-bMAE thấp hơn là tốt hơn) ===")
    print(
        unseen[["run", "wbmae", "fold_std", "bmae", "mae", "pearsonr"]]
        .round(2)
        .to_string(index=False)
    )

    bin_rows, oofs = [], {}
    for run in unseen["run"]:
        p = _oof_path(rep, run)
        if not p.exists():
            print(f"[bỏ qua] chưa có OOF cho {run} ({p.name})")
            continue
        oof = pd.read_csv(p)
        oofs[run] = oof
        bin_rows.append(dict(run=run, **dict(zip(BIN_LABELS, bin_mae(oof), strict=True))))
    if not bin_rows:
        return
    bdf = pd.DataFrame(bin_rows)
    bdf.to_csv(rep / "t13_bin_mae.csv", index=False)
    print("\n=== MAE THEO BIN (giây) ===")
    print(bdf.round(1).to_string(index=False))

    fig, ax = plt.subplots(figsize=(9, 4.5))
    width = 0.8 / len(bdf)
    for k, (_, r) in enumerate(bdf.iterrows()):
        ax.bar(np.arange(4) + k * width, [r[b] for b in BIN_LABELS], width, label=r["run"])
    ax.set_xticks(np.arange(4) + 0.4 - width / 2, BIN_LABELS)
    ax.set_ylabel("MAE (giây)")
    ax.set_title("MAE theo bin thời gian còn lại đến N2 (OOF, người lạ)")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(rep / "t13_bin_mae.png", dpi=150)
    plt.close(fig)

    best = unseen.iloc[0]["run"]
    if best in oofs:
        oof = oofs[best]
        rng = np.random.default_rng(args.seed)
        recs = rng.choice(
            oof["rec_id"].unique(),
            size=min(args.n_examples, oof["rec_id"].nunique()),
            replace=False,
        )
        fig, axes = plt.subplots(len(recs), 1, figsize=(9, 2.6 * len(recs)), sharex=False)
        axes = np.atleast_1d(axes)
        for ax, rid in zip(axes, recs, strict=True):
            d = oof[oof["rec_id"] == rid]
            ax.plot(d["elapsed_time"], d["y"], label="thực tế")
            ax.plot(d["elapsed_time"], d["y_pred"], label="dự đoán")
            ax.set_title(rid, fontsize=9)
            ax.set_ylabel("giây đến N2")
        axes[0].legend()
        axes[-1].set_xlabel("thời gian từ đầu bản ghi (s)")
        fig.suptitle(f"Dự đoán vs thực tế ({best})")
        fig.tight_layout()
        fig.savefig(rep / "t13_pred_vs_true.png", dpi=150)
        plt.close(fig)
    print(f"\nĐã ghi file vào {rep}/")


if __name__ == "__main__":
    main()
