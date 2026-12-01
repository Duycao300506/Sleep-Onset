"""Smoke test môi trường: thư viện import được và config khớp luật cuộc thi."""

import numpy as np
from scipy import signal

from configs import Config


def test_imports():
    import lightgbm  # noqa: F401
    import mne  # noqa: F401
    import sklearn  # noqa: F401
    import torch

    assert torch.zeros(1, 4, 640).shape == (1, 4, 640)


def test_gpu_if_present():
    """Có GPU NVIDIA thì torch phải thấy CUDA và chạy được conv1d trên đó."""
    import shutil

    import pytest
    import torch

    if shutil.which("nvidia-smi") is None:
        pytest.skip("máy không có GPU NVIDIA")
    assert torch.cuda.is_available(), "torch đang là bản CPU, cài lại bản CUDA"
    x = torch.randn(8, 4, 640, device="cuda")
    w = torch.randn(16, 4, 7, device="cuda")
    assert torch.nn.functional.conv1d(x, w).is_cuda


def test_config_contract():
    assert Config.FS == 128
    assert Config.SEQ_LEN == 640
    assert Config.CHANNEL_NAMES == ["TP9", "AF7", "AF8", "TP10"]
    assert Config.BIN_WEIGHTS == [10.0, 5.0, 3.0, 1.0]


def test_causal_filter_is_chunk_invariant():
    """Lọc từng cửa sổ có giữ state == lọc cả bản ghi một lần (tính nhân quả)."""
    rng = np.random.default_rng(0)
    x = rng.standard_normal((4, 640 * 6))
    sos = signal.butter(4, [0.5, 40], btype="bandpass", fs=Config.FS, output="sos")
    full = signal.sosfilt(sos, x, axis=-1)

    zi = np.zeros((sos.shape[0], 4, 2))
    parts = []
    for k in range(6):
        y, zi = signal.sosfilt(sos, x[:, k * 640 : (k + 1) * 640], axis=-1, zi=zi)
        parts.append(y)
    np.testing.assert_allclose(np.concatenate(parts, axis=-1), full, atol=1e-10)
