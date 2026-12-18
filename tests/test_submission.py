"""Unit test cho submission.py: giao diện Track 03, nhân quả, streaming == offline, reset_state & deepcopy."""

from __future__ import annotations

import copy
from pathlib import Path

import numpy as np
import pytest
import torch

from configs import Config
from src.data import dsp
from src.data.export import make_windows
from src.deep_learning.t12_cnn_gru import CNNCausalGRU
from submission import (
    SleepOnsetSubmission,
    bundle_checkpoints,
    infer_model_kwargs_from_state_dict,
    run_demo,
)


def _fake_raw_eeg(n_win: int = 10, seed: int = 0) -> np.ndarray:
    """Sinh EEG thô (µV) có DC offset, sóng alpha 10 Hz và nhiễu điện lưới 60 Hz."""
    rng = np.random.default_rng(seed)
    t = np.arange(n_win * Config.SEQ_LEN, dtype=np.float64) / float(Config.FS)
    wave = 20.0 * np.sin(2 * np.pi * 10.0 * t) + 12.0 * np.sin(2 * np.pi * 60.0 * t)
    return (wave[None, :] + 600.0 + 6.0 * rng.standard_normal((Config.IN_CHANNELS, t.size))).astype(
        np.float32
    )


def _save_dummy_fold_checkpoints(ckpt_dir: Path, n_folds: int = 3, aux_dim: int = 2) -> list[Path]:
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    paths: list[Path] = []
    for fold in range(n_folds):
        torch.manual_seed(Config.SEED + fold)
        model = CNNCausalGRU(d_model=32, gru_hidden=32, gru_layers=1, dropout=0.2, aux_dim=aux_dim)
        p = ckpt_dir / f"t12_fold{fold}_best.pt"
        torch.save(model.state_dict(), p)
        paths.append(p)
    return paths


@pytest.mark.parametrize("aux_dim", [2, 0])
def test_submission_streaming_equals_offline_ensemble(tmp_path: Path, aux_dim: int):
    """Streaming từng cửa sổ thô (1, 4, 640) qua submission.py phải trùng hệt pipeline offline."""
    ckpt_dir = tmp_path / f"ckpts_aux{aux_dim}"
    _save_dummy_fold_checkpoints(ckpt_dir, n_folds=3, aux_dim=aux_dim)

    sub = SleepOnsetSubmission(checkpoints=ckpt_dir, device="cpu")
    assert sub.n_models == 3
    assert sub.aux_dim == aux_dim

    x_raw = _fake_raw_eeg(n_win=10, seed=7)
    x_raw[1, Config.SEQ_LEN * 3 + 17] = np.nan  # kiểm tra cả xử lý NaN nhân quả

    # --- Luồng offline chuẩn (giống export.py + dataset.py + train.py) ---
    xf = dsp.preprocess_signal(x_raw, clip=False)
    X_f, _, _ = make_windows(xf, 1e9)
    X_raw_w, _, _ = make_windows(x_raw, 1e9)
    qc = dsp.window_qc(X_f, X_raw_w)
    Xn, _ = dsp.causal_normalize(dsp.soft_clip(X_f), qc["bad"])

    x_seq = torch.from_numpy(Xn).unsqueeze(0)  # (1, L, 4, 640)
    if aux_dim == 2:
        elapsed = torch.arange(1, len(Xn) + 1, dtype=torch.float32) * float(Config.WINDOW_SEC)
        elapsed_norm = (elapsed / float(Config.TARGET_CAP_SEC)).clamp(0.0, 2.5)
        bad_flag = torch.from_numpy(qc["bad"].astype(np.float32))
        aux_seq = torch.stack([elapsed_norm, bad_flag], dim=-1).unsqueeze(0)
    else:
        aux_seq = None

    offline_fold_preds = [
        m.predict(x_seq, use_stored_state=False, aux=aux_seq).squeeze(0) for m in sub.models
    ]
    offline_ens = torch.clamp(
        torch.stack(offline_fold_preds, dim=0).mean(dim=0),
        min=0.0,
        max=float(Config.TARGET_CAP_SEC),
    )

    # --- Luồng streaming từng cửa sổ một (1, 4, 640) qua submission.py ---
    sub.reset_state()
    stream_preds = []
    for k in range(10):
        win = torch.from_numpy(x_raw[:, k * Config.SEQ_LEN : (k + 1) * Config.SEQ_LEN]).unsqueeze(0)
        p = sub.predict(win)
        assert p.shape == (1,)
        assert p.dtype == torch.float32
        assert torch.isfinite(p).all()
        assert 0.0 <= float(p.item()) <= Config.TARGET_CAP_SEC
        stream_preds.append(p.squeeze(0))
    stream_ens = torch.stack(stream_preds)

    assert torch.allclose(stream_ens, offline_ens, atol=1e-2, rtol=1e-4)


def test_submission_reset_state_deepcopy_and_causality(tmp_path: Path):
    """Kiểm tra reset_state(), copy.deepcopy() (cả giữa chừng lẫn sau reset) và tính nhân quả."""
    ckpt_dir = tmp_path / "ckpts"
    _save_dummy_fold_checkpoints(ckpt_dir, n_folds=2, aux_dim=2)
    sub = SleepOnsetSubmission(checkpoints=ckpt_dir, device="cpu")

    x1 = _fake_raw_eeg(n_win=6, seed=11)
    x2 = _fake_raw_eeg(n_win=6, seed=99)

    # Chạy lần 1
    sub.reset_state()
    pass1 = [
        sub.predict(torch.from_numpy(x1[:, k * Config.SEQ_LEN : (k + 1) * Config.SEQ_LEN]).unsqueeze(0))
        for k in range(6)
    ]

    # Làm bẩn trạng thái bằng bản ghi khác rồi reset_state() -> chạy lại x1 phải khớp 100%
    _ = sub.predict(torch.from_numpy(x2[:, : Config.SEQ_LEN]).unsqueeze(0))
    sub.reset_state()
    assert sub.preprocessor.n_seen == 0
    assert sub.preprocessor.filter.zi is None
    assert all(m.hidden_state is None for m in sub.models)

    pass2 = [
        sub.predict(torch.from_numpy(x1[:, k * Config.SEQ_LEN : (k + 1) * Config.SEQ_LEN]).unsqueeze(0))
        for k in range(6)
    ]
    assert torch.allclose(torch.cat(pass1), torch.cat(pass2), atol=1e-6)

    # Kiểm tra copy.deepcopy giữa chừng streaming (độc lập trạng thái)
    sub.reset_state()
    for k in range(3):
        sub.predict(torch.from_numpy(x1[:, k * Config.SEQ_LEN : (k + 1) * Config.SEQ_LEN]).unsqueeze(0))
    sub_clone = copy.deepcopy(sub)

    # Đẩy tiếp bản ghi x1 trên bản clone, còn bản gốc đẩy dữ liệu nhiễu x2 -> không ảnh hưởng nhau
    _ = sub.predict(torch.from_numpy(x2[:, : Config.SEQ_LEN]).unsqueeze(0))
    clone_tail = [
        sub_clone.predict(
            torch.from_numpy(x1[:, k * Config.SEQ_LEN : (k + 1) * Config.SEQ_LEN]).unsqueeze(0)
        )
        for k in range(3, 6)
    ]
    assert torch.allclose(torch.cat(clone_tail), torch.cat(pass1[3:]), atol=1e-6)

    # Kiểm tra tính nhân quả: thay đổi phần tương lai không đổi dự đoán các cửa sổ trước đó
    x1_future_mod = x1.copy()
    x1_future_mod[:, 3 * Config.SEQ_LEN :] = 5000.0
    sub.reset_state()
    early_mod = [
        sub.predict(
            torch.from_numpy(
                x1_future_mod[:, k * Config.SEQ_LEN : (k + 1) * Config.SEQ_LEN]
            ).unsqueeze(0)
        )
        for k in range(3)
    ]
    assert torch.allclose(torch.cat(early_mod), torch.cat(pass1[:3]), atol=1e-6)


def test_submission_handles_extreme_artifacts_and_nans():
    """Đầu vào toàn NaN, +/-inf, biên độ cực lớn hoặc phẳng 0 đều phải trả về số hữu hạn [0, 600]."""
    sub = SleepOnsetSubmission(allow_random_init=True, default_aux_dim=2, device="cpu")
    sub.reset_state()

    cases = [
        torch.full((1, Config.IN_CHANNELS, Config.SEQ_LEN), float("nan")),
        torch.zeros((1, Config.IN_CHANNELS, Config.SEQ_LEN)),
        torch.full((1, Config.IN_CHANNELS, Config.SEQ_LEN), 1e6),
        torch.tensor(
            np.where(
                np.arange(Config.SEQ_LEN) % 2 == 0,
                np.inf,
                -np.inf,
            )[None, None, :].repeat(Config.IN_CHANNELS, axis=1),
            dtype=torch.float32,
        ),
    ]
    for x_case in cases:
        out = sub.predict(x_case)
        assert out.shape == (1,)
        assert torch.isfinite(out).all()
        assert 0.0 <= float(out.item()) <= Config.TARGET_CAP_SEC


def test_bundle_checkpoints_roundtrip_and_demo(tmp_path: Path):
    """Đóng gói 3 checkpoint thành 1 file bundle cho kết quả trùng hệt và chạy demo xuất được PNG."""
    ckpt_dir = tmp_path / "ckpts"
    paths = _save_dummy_fold_checkpoints(ckpt_dir, n_folds=3, aux_dim=2)

    sd = torch.load(paths[0], map_location="cpu", weights_only=True)
    inferred = infer_model_kwargs_from_state_dict(sd)
    assert inferred["d_model"] == 32 and inferred["gru_hidden"] == 32 and inferred["aux_dim"] == 2

    bundle_file = bundle_checkpoints(ckpt_dir, tmp_path / "submission_weights.pt")
    assert bundle_file.is_file()

    sub_dir = SleepOnsetSubmission(checkpoints=ckpt_dir, device="cpu")
    sub_bundle = SleepOnsetSubmission(checkpoints=bundle_file, device="cpu")
    assert sub_dir.n_models == sub_bundle.n_models == 3

    x_raw = _fake_raw_eeg(n_win=5, seed=21)
    p_dir = sub_dir.predict(
        x_raw.reshape(Config.IN_CHANNELS, 5, Config.SEQ_LEN).transpose(1, 0, 2)
    )
    p_bundle = sub_bundle.predict(
        x_raw.reshape(Config.IN_CHANNELS, 5, Config.SEQ_LEN).transpose(1, 0, 2)
    )
    assert p_dir.shape == (5,)
    assert torch.allclose(p_dir, p_bundle, atol=1e-6)

    plot_path = tmp_path / "demo.png"
    res = run_demo(
        submission=sub_bundle,
        x_uv=x_raw,
        rec_id="test_rec",
        n2_onset=25.0,
        trim_start_s=5.0,
        print_step=2,
        out_plot=plot_path,
    )
    assert res["n_windows"] == 4
    assert np.isfinite(res["wbmae"])
    assert plot_path.is_file() and plot_path.stat().st_size > 0
