"""Test Phần 1: đọc dữ liệu, DSP nhân quả, nhãn, trọng số W-bMAE, fold, Dataset."""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch

from configs import Config
from src.data import dsp
from src.data.bids import build_labels, read_recording
from src.data.dataset import SleepSequenceDataset, collate_sequences, wbmae_weights
from src.data.export import make_windows, process_one
from src.data.folds import assign_folds, split_fold
from src.eval.wbmae import compute_recording_wbmae

RNG = np.random.default_rng(0)


def fake_eeg(n_win=40, offset=800.0):
    """EEG giả: alpha 10 Hz + nhiễu 60 Hz + DC offset lớn, đơn vị µV."""
    t = np.arange(n_win * 640) / 128
    x = 20 * np.sin(2 * np.pi * 10 * t) + 15 * np.sin(2 * np.pi * 60 * t)
    return (x + offset + 5 * RNG.standard_normal((4, t.size))).astype(np.float32)


def write_bids(root: Path, pid="sub-001", sid="ses-001", n2=200.0, dur_win=60):
    """Tạo một bản ghi BIDS/BrainVision tối thiểu giống nm000287."""
    eeg_dir = root / pid / sid / "eeg"
    eeg_dir.mkdir(parents=True)
    stem = f"{pid}_{sid}_task-sleeponset"
    x = fake_eeg(dur_win)
    # Đảo thứ tự kênh trong file để test việc sắp lại TP9, AF7, AF8, TP10.
    order = ["AF7", "TP9", "TP10", "AF8"]
    idx = [Config.CHANNEL_NAMES.index(c) for c in order]
    x[idx].T.astype("<f4").tofile(eeg_dir / f"{stem}_eeg.eeg")
    ch = "\n".join(f"Ch{i + 1}={c},,0.1,µV" for i, c in enumerate(order))
    (eeg_dir / f"{stem}_eeg.vhdr").write_text(
        "Brain Vision Data Exchange Header File Version 1.0\n[Common Infos]\n"
        f"DataFile={stem}_eeg.eeg\nDataOrientation=MULTIPLEXED\nNumberOfChannels=4\n"
        "SamplingInterval=7812.5\n[Binary Infos]\nBinaryFormat=IEEE_FLOAT_32\n"
        f"[Channel Infos]\n{ch}\n",
        encoding="utf-8",
    )
    (eeg_dir / f"{stem}_events.tsv").write_text(
        f"onset\tduration\ttrial_type\tvalue\tsample\n{n2}\t0.0\tn2_onset\t1\t{int(n2 * 128)}\n"
    )
    sess = root / pid / f"{pid}_sessions.tsv"
    header = not sess.exists()
    with sess.open("a") as f:
        if header:
            f.write(
                "session_id\tsplit\trecording_duration\tsample_count\tn2_onset\t"
                "qc_50hz_peak_channels\tqc_60hz_peak_channels\tqc_large_amplitude_channels\n"
            )
        f.write(f"{sid}\ttrain\t{dur_win * 5}\t{dur_win * 640}\t{n2}\t0\t4\t0\n")
    return x


# ---------------------------------------------------------------- đọc dữ liệu
def test_read_bids_reorders_channels_and_crops(tmp_path):
    x = write_bids(tmp_path, n2=203.0)
    labels = build_labels(tmp_path)
    row = labels.iloc[0]
    assert row.n_windows == 40  # floor(203 / 5)
    sig = read_recording(tmp_path, row)
    assert sig.shape == (4, 40 * 640)
    np.testing.assert_allclose(sig, x[:, : 40 * 640])


def test_windows_and_target():
    X, y, onset = make_windows(fake_eeg(10), n2_onset=50.0)
    assert X.shape == (10, 4, 640)
    assert y[-1] == 0.0 and y[0] == 45.0  # nhãn tại CUỐI cửa sổ
    assert np.all(np.diff(y) == -5.0)
    _, y2, _ = make_windows(fake_eeg(200), n2_onset=1000.0)
    assert y2.max() == 600.0  # kẹp trần


# ---------------------------------------------------------------- DSP
def test_filter_is_causal():
    x = fake_eeg(6)
    y1 = dsp.preprocess_signal(x)
    x2 = x.copy()
    x2[:, 3 * 640 :] = RNG.standard_normal((4, 3 * 640)) * 1000  # đổi "tương lai"
    y2 = dsp.preprocess_signal(x2)
    np.testing.assert_array_equal(y1[:, : 3 * 640], y2[:, : 3 * 640])


def test_filter_removes_dc_and_line_noise():
    y = dsp.preprocess_signal(fake_eeg(20))[:, 640 * 5 :]  # bỏ giai đoạn khởi động
    assert abs(y.mean()) < 1.0  # DC 800 µV đã bị loại
    f = np.fft.rfftfreq(y.shape[1], 1 / 128)
    p = np.abs(np.fft.rfft(y, axis=-1)).mean(0)
    assert p[np.argmin(abs(f - 60))] < 0.05 * p[np.argmin(abs(f - 10))]


def test_streaming_equals_offline():
    """StreamingPreprocessor từng cửa sổ == xử lý offline cả bản ghi + causal_normalize."""
    x = fake_eeg(12)
    x[1, 640 * 4 + 5] = np.nan  # có NaN
    Xf, _, _ = make_windows(dsp.preprocess_signal(x, clip=False), 1e9)
    qc = dsp.window_qc(Xf)
    Xn, _ = dsp.causal_normalize(dsp.soft_clip(Xf), qc["bad"])

    pre = dsp.StreamingPreprocessor()
    pre.reset()
    outs = [pre(x[:, k * 640 : (k + 1) * 640])[0] for k in range(12)]
    np.testing.assert_allclose(np.stack(outs), Xn, rtol=1e-4, atol=1e-4)
    pre.reset()
    assert pre.n_seen == 0 and pre.filter.zi is None


def test_qc_flags():
    X = np.stack([dsp.preprocess_signal(fake_eeg(1, 0))] * 3)  # (3, 4, 640)
    X[1, :2] = 0.0  # 2 kênh phẳng
    X[2, 0, ::50] = 2000  # gai lớn trên 1 kênh
    qc = dsp.window_qc(X)
    assert qc["bad"].tolist() == [False, True, False]
    assert qc["bad_ch"][2, 0] and qc["n_bad"][2] == 1


# ---------------------------------------------------------------- nhãn / fold
def test_wbmae_weights_match_official_metric():
    y = np.clip(np.arange(700, 0, -5.0) - 5, 0, 600).astype(np.float32)
    pred = np.clip(y + RNG.normal(0, 30, y.size), 0, 600)  # wbmae.py của nhóm kẹp dự đoán
    w = wbmae_weights(y)
    assert np.isclose(w.sum(), 1.0)
    assert np.isclose((w * np.abs(pred - y)).sum(), compute_recording_wbmae(y, pred))


def test_folds_group_by_participant():
    df = pd.DataFrame(
        dict(
            rec_id=[f"r{i}" for i in range(60)],
            participant_id=[f"p{i // 3}" for i in range(60)],
            n2_onset=RNG.uniform(60, 1500, 60),
        )
    )
    df = assign_folds(df, n_folds=5)
    assert set(df.fold) == set(range(5))
    assert df.groupby("participant_id").fold.nunique().max() == 1
    tr, va = split_fold(df, 0)
    assert len(tr) + len(va) == 60


# ---------------------------------------------------------------- export + Dataset
def test_export_and_dataset(tmp_path):
    bids, out = tmp_path / "bids", tmp_path / "out"
    write_bids(bids, "sub-001", "ses-001", n2=200.0)
    write_bids(bids, "sub-002", "ses-001", n2=150.0)
    (out / "windows").mkdir(parents=True)
    labels = build_labels(bids)
    for r in labels.to_dict("records"):
        process_one(str(bids), r, str(out))
    labels.assign(fold=0).to_csv(out / "labels.csv", index=False)

    ds = SleepSequenceDataset(out, train=True, max_drop_s=50, max_len=20)
    batch = collate_sequences([ds[0], ds[1]])
    B, L = batch["y"].shape
    assert batch["x"].shape == (B, L, 4, 640) and batch["x"].dtype == torch.float32
    assert L <= 20
    assert torch.allclose(batch["w"].sum(1), torch.ones(B))
    assert not batch["mask"].all() or len(set(map(len, [ds[0]["y"], ds[1]["y"]]))) == 1

    ev = SleepSequenceDataset(out, train=False)
    assert len(ev[0]["y"]) == 40 and float(ev[0]["y"][-1]) == 0.0


@pytest.mark.skipif(not Path(Config.LOCAL_DATA_DIR).exists(), reason="chưa có dataset local")
def test_real_dataset_labels():
    labels = build_labels(Config.LOCAL_DATA_DIR)
    assert len(labels) == 540 and labels.participant_id.nunique() == 203
    assert labels.split.value_counts().to_dict() == {"train": 500, "test": 40}
    sig = read_recording(Config.LOCAL_DATA_DIR, labels.iloc[0])
    assert sig.shape == (4, labels.iloc[0].n_windows * 640)
    assert 0.5 < np.median(np.abs(sig - np.median(sig, 1, keepdims=True))) < 200  # µV
