"""Unit test cho T13: trọng số 10/5/3/1, Weighted L1, sampler theo bản ghi và các chế độ train."""

from __future__ import annotations

import numpy as np
import pytest
import torch
from torch.utils.data import DataLoader, Dataset

from configs import Config
from src.data.dataset import collate_sequences, wbmae_weights
from src.deep_learning.t12_cnn_gru import CNNCausalGRU
from src.deep_learning.t13_sampling import (
    build_record_sampler,
    compute_sample_weights,
    record_sampling_weights,
    weighted_l1_loss,
)
from src.deep_learning.train import build_point_weights, train_one_epoch


class _SyntheticSequenceDataset(Dataset):
    def __init__(self, n_recs: int = 4):
        rng = np.random.default_rng(Config.SEED)
        self.items = []
        for i in range(n_recs):
            n_win = 6 + i * 4
            x = rng.standard_normal((n_win, Config.IN_CHANNELS, Config.SEQ_LEN)).astype(np.float32)
            y = np.clip(np.arange(n_win, 0, -1, dtype=np.float32) * 20.0 - 20.0, 0.0, 600.0)
            self.items.append(
                dict(
                    rec_id=f"sub-00{i + 1}_ses-001",
                    x=torch.from_numpy(x),
                    y=torch.from_numpy(y),
                    w=torch.from_numpy(wbmae_weights(y)),
                    elapsed=torch.arange(1, n_win + 1, dtype=torch.float32) * Config.WINDOW_SEC,
                    bad=torch.zeros(n_win, dtype=torch.bool),
                )
            )

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, idx: int) -> dict:
        return self.items[idx]


def test_sample_weights_follow_10_5_3_1_bins():
    y = np.array([0.0, 39.9, 40.0, 89.9, 90.0, 299.9, 300.0, 600.0])
    w = compute_sample_weights(y)
    assert w.tolist() == [10.0, 10.0, 5.0, 5.0, 3.0, 3.0, 1.0, 1.0]
    # Hỗ trợ tensor 2D và giữ shape
    assert compute_sample_weights(torch.tensor([[0.0, 100.0], [50.0, 500.0]])).shape == (2, 2)


def test_weighted_l1_loss_respects_weights_and_mask():
    preds = torch.tensor([[10.0, 10.0, 10.0]])
    targets = torch.tensor([[0.0, 0.0, 0.0]])
    weights = torch.tensor([[10.0, 1.0, 100.0]])
    mask = torch.tensor([[True, True, False]])
    # (10*10 + 1*10) / 2 cửa sổ thật; cửa sổ thứ 3 bị mask nên không tính
    assert weighted_l1_loss(preds, targets, weights, mask).item() == pytest.approx(55.0)
    assert weighted_l1_loss(preds, targets).item() == pytest.approx(10.0)


def test_record_weights_prefer_records_with_more_near_onset_windows():
    w = record_sampling_weights([100.0, 900.0, 1500.0])
    assert w[0] > w[1] > w[2] > 0.0
    # power làm chênh lệch rõ hơn nhưng giữ nguyên thứ tự
    w2 = record_sampling_weights([100.0, 900.0, 1500.0], power=2.0)
    assert (w2[0] / w2[2]) > (w[0] / w[2])


def test_record_sampler_oversamples_heavy_records_and_is_seeded():
    sampler = build_record_sampler([10.0, 1.0], num_samples=2000, seed=0)
    idx = np.array(list(sampler))
    assert idx.min() >= 0 and idx.max() <= 1 and len(idx) == 2000
    assert (idx == 0).sum() > 1.5 * (idx == 1).sum()
    again = np.array(list(build_record_sampler([10.0, 1.0], num_samples=2000, seed=0)))
    assert np.array_equal(idx, again)


@pytest.mark.parametrize("mode", ["metric", "fixed", "none"])
def test_point_weights_sum_to_one_per_record(mode):
    dl = DataLoader(_SyntheticSequenceDataset(4), batch_size=4, collate_fn=collate_sequences)
    batch = next(iter(dl))
    w = build_point_weights(batch, torch.device("cpu"), mode)
    assert w.shape == batch["y"].shape
    assert torch.allclose(w.sum(dim=1), torch.ones(4), atol=1e-4)
    assert (w[~batch["mask"]] == 0).all()


def test_point_weights_invalid_mode_raises():
    dl = DataLoader(_SyntheticSequenceDataset(2), batch_size=2, collate_fn=collate_sequences)
    with pytest.raises(ValueError):
        build_point_weights(next(iter(dl)), torch.device("cpu"), "bogus")


@pytest.mark.parametrize("weight_mode", ["metric", "fixed", "none"])
@pytest.mark.parametrize("smooth_beta", [0.0, 5.0])
def test_train_one_epoch_runs_for_all_loss_and_weight_modes(weight_mode, smooth_beta):
    torch.manual_seed(Config.SEED)
    sampler = build_record_sampler([4.0, 3.0, 2.0, 1.0], num_samples=4, seed=1)
    dl = DataLoader(
        _SyntheticSequenceDataset(4), batch_size=2, sampler=sampler, collate_fn=collate_sequences
    )
    model = CNNCausalGRU(d_model=32, gru_hidden=32, aux_dim=2)
    opt = torch.optim.AdamW(model.parameters(), lr=5e-4)
    loss = train_one_epoch(
        model,
        dl,
        opt,
        torch.device("cpu"),
        use_aux=True,
        smooth_beta=smooth_beta,
        chunk_size=16,
        weight_mode=weight_mode,
    )
    assert np.isfinite(loss) and loss > 0.0
