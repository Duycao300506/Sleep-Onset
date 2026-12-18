"""Xuất dữ liệu đã xử lý cho Phần 2 (baseline) và Phần 3 (deep learning).

Chạy từ thư mục gốc repo:

    python -m src.data.export                       # dùng Config.LOCAL_DATA_DIR / PROCESSED_DIR
    python -m src.data.export --bids D:/nm000287 --out D:/processed --jobs 8

Đầu ra (trong ``--out``):
    labels.csv            mỗi dòng 1 bản ghi: rec_id, participant_id, split, n2_onset,
                          n_windows, cờ QC của dataset, fold, tỉ lệ cửa sổ xấu ...
    windows/{rec_id}.npz  X        float16 (W, 4, 640)  µV đã lọc nhân quả + kẹp mềm
                          y        float32 (W,)         giây tới N2, kẹp [0, 600]
                          onset_s  float32 (W,)         giây bắt đầu cửa sổ
                          bad      bool    (W,)         cửa sổ xấu (>= 2 kênh xấu)
                          n_bad    int8    (W,)
                          bad_ch   bool    (W, 4)
                          scale_uv float32 (W, 4)       biên độ MAD mỗi kênh
    qc_summary.csv        thống kê QC theo bản ghi
    meta.json             tham số DSP đã dùng (để chép sang submission.py)
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

from configs import Config
from src.data import dsp
from src.data.bids import WIN, build_labels, read_recording
from src.data.folds import assign_folds

WIN_S = Config.WINDOW_SEC
CAP = Config.TARGET_CAP_SEC


def make_windows(x: np.ndarray, n2_onset: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(C, N) -> X (W, C, 640), y (W,), onset_s (W,). Nhãn tính tại cuối cửa sổ."""
    n_w = x.shape[1] // WIN
    X = x[:, : n_w * WIN].reshape(x.shape[0], n_w, WIN).transpose(1, 0, 2)
    onset = np.arange(n_w, dtype=np.float32) * WIN_S
    y = np.clip(n2_onset - (onset + WIN_S), 0.0, CAP).astype(np.float32)
    return X, y, onset


def process_one(bids_root: str, row: dict, out_dir: str) -> dict:
    x_raw = read_recording(bids_root, row)
    xf = dsp.preprocess_signal(x_raw, clip=False)
    X_f, y, onset = make_windows(xf, row["n2_onset"])
    X_raw, _, _ = make_windows(x_raw, row["n2_onset"])
    qc = dsp.window_qc(X_f, X_raw)  # QC trên tín hiệu đã lọc, CHƯA kẹp
    X = dsp.soft_clip(X_f)
    np.savez(
        Path(out_dir) / "windows" / f"{row['rec_id']}.npz",
        X=X.astype(np.float16),
        y=y,
        onset_s=onset,
        bad=qc["bad"],
        n_bad=qc["n_bad"],
        bad_ch=qc["bad_ch"],
        scale_uv=dsp.robust_scale(X).astype(np.float32),
    )
    return dict(
        rec_id=row["rec_id"],
        n_windows_saved=len(y),
        frac_bad=float(qc["bad"].mean()) if len(y) else np.nan,
        frac_bad_ch=qc["bad_ch"].mean(0).round(4).tolist(),
        median_scale_uv=np.median(dsp.robust_scale(X), axis=0).round(2).tolist(),
        raw_abs_median_uv=float(np.median(np.abs(x_raw))),
        nonfinite=int((~np.isfinite(x_raw)).sum()),
    )


def main(argv=None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--bids", default=Config.LOCAL_DATA_DIR)
    ap.add_argument("--out", default=Config.PROCESSED_DIR)
    ap.add_argument("--jobs", type=int, default=8)
    ap.add_argument("--limit", type=int, default=None, help="chỉ xử lý N bản ghi đầu (thử nhanh)")
    args = ap.parse_args(argv)

    out = Path(args.out)
    (out / "windows").mkdir(parents=True, exist_ok=True)
    labels = assign_folds(build_labels(args.bids))
    rows = labels.to_dict("records")[: args.limit]
    print(f"{len(rows)} recordings, {labels.participant_id.nunique()} participants -> {out}")

    t0 = time.time()
    stats = Parallel(n_jobs=args.jobs, verbose=5)(
        delayed(process_one)(args.bids, r, str(out)) for r in rows
    )
    qc = pd.DataFrame(stats)
    labels = labels.merge(qc[["rec_id", "frac_bad"]], on="rec_id", how="left")
    labels.to_csv(out / "labels.csv", index=False)
    qc.to_csv(out / "qc_summary.csv", index=False)
    meta = dict(
        fs=Config.FS,
        win=WIN,
        target="clip(n2_onset - window_end, 0, 600)",
        highpass_hz=dsp.HIGHPASS_HZ,
        lowpass_hz=dsp.LOWPASS_HZ,
        notch_hz=list(dsp.NOTCH_HZ),
        notch_q=dsp.NOTCH_Q,
        clip_uv=dsp.CLIP_UV,
        norm_alpha=dsp.NORM_ALPHA,
        qc=dsp.QC,
        storage="X float16 µV filtered+clipped, NOT normalised (normalise in Dataset)",
    )
    (out / "meta.json").write_text(json.dumps(meta, indent=2))

    assert (
        qc.n_windows_saved.values == labels.set_index("rec_id").loc[qc.rec_id, "n_windows"].values
    ).all()
    print(
        f"Done {len(qc)} recordings in {time.time() - t0:.0f}s | "
        f"{qc.n_windows_saved.sum()} windows | bad windows {np.average(qc.frac_bad, weights=qc.n_windows_saved):.1%} | "
        f"NaN {qc.nonfinite.sum()}"
    )


if __name__ == "__main__":
    main()
