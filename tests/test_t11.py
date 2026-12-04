"""Unit test cho mô hình T11 (SingleWindowCNN) và vòng train/eval trên dữ liệu giả."""

from __future__ import annotations

import copy

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

from configs import Config
from src.data.dataset import collate_sequences, wbmae_weights
from src.deep_learning.t11_cnn import SingleWindowCNN
from src.deep_learning.train_t11 import evaluate, train_one_epoch


class _SyntheticSequenceDataset(Dataset):
    def __init__(self, n_recs: int = 4):
        rng = np.random.default_rng(Config.SEED)
        self.items = []
        for i in range(n_recs):
            n_win = 8 + i * 3
            x = rng.standard_normal((n_win, Config.IN_CHANNELS, Config.SEQ_LEN)).astype(np.float32)
            y = np.clip(np.arange(n_win, 0, -1, dtype=np.float32) * 20.0 - 20.0, 0.0, 600.0)
            w = wbmae_weights(y)
            self.items.append(
                dict(
                    rec_id=f"sub-00{i + 1}_ses-001",
                    x=torch.from_numpy(x),
                    y=torch.from_numpy(y),
                    w=torch.from_numpy(w),
                    elapsed=torch.arange(1, n_win + 1, dtype=torch.float32) * Config.WINDOW_SEC,
                    bad=torch.zeros(n_win, dtype=torch.bool),
                )
            )

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, idx: int) -> dict:
        return self.items[idx]


def test_t11_forward_predict_stateless_and_deepcopy():
    torch.manual_seed(Config.SEED)
    model = SingleWindowCNN(d_model=32)

    # 3D single-window input
    x3 = torch.randn(4, Config.IN_CHANNELS, Config.SEQ_LEN)
    raw_out = model(x3)
    assert raw_out.shape == (4,)
    assert torch.isfinite(raw_out).all()

    pred_out = model.predict(x3)
    assert pred_out.shape == (4,)
    assert (pred_out >= 0.0).all() and (pred_out <= Config.TARGET_CAP_SEC).all()

    # 4D sequence input (vẫn độc lập từng cửa sổ)
    x4 = torch.randn(2, 5, Config.IN_CHANNELS, Config.SEQ_LEN)
    pred_seq = model.predict(x4)
    assert pred_seq.shape == (2, 5)
    assert torch.allclose(pred_seq[0], model.predict(x4[0]), atol=1e-5)

    # Stateless & reset_state & deepcopy
    x_one = torch.randn(1, Config.IN_CHANNELS, Config.SEQ_LEN)
    model.reset_state()
    p_before = model.predict(x_one)
    _ = model.predict(torch.randn(1, Config.IN_CHANNELS, Config.SEQ_LEN))
    p_after = model.predict(x_one)
    assert torch.allclose(p_before, p_after)

    model_copy = copy.deepcopy(model)
    assert torch.allclose(p_before, model_copy.predict(x_one))


def test_t11_train_and_evaluate_with_padding_mask():
    torch.manual_seed(Config.SEED)
    ds = _SyntheticSequenceDataset(n_recs=4)
    dl = DataLoader(ds, batch_size=2, shuffle=False, collate_fn=collate_sequences)

    device = torch.device("cpu")
    model = SingleWindowCNN(d_model=32).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)

    before = model.head[-1].weight.detach().clone()
    train_loss = train_one_epoch(model, dl, optimizer, device, chunk_size=16)
    after = model.head[-1].weight.detach()

    assert np.isfinite(train_loss) and train_loss > 0.0
    assert not torch.equal(before, after)

    wbmae, y_true_dict, y_pred_dict = evaluate(model, dl, device, chunk_size=16)
    assert np.isfinite(wbmae)
    assert set(y_true_dict.keys()) == {f"sub-00{i + 1}_ses-001" for i in range(4)}
    for rid in y_true_dict:
        assert y_pred_dict[rid].shape == y_true_dict[rid].shape
        assert np.all((y_pred_dict[rid] >= 0.0) & (y_pred_dict[rid] <= Config.TARGET_CAP_SEC))
