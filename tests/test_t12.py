"""Unit test cho mô hình T12 (CNNCausalGRU) và pipeline train.py chống sập fold."""

from __future__ import annotations

import copy

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

from configs import Config
from src.data.dataset import collate_sequences, wbmae_weights
from src.deep_learning.t12_cnn_gru import CNNCausalGRU
from src.deep_learning.train import evaluate, train_one_epoch


class _SyntheticSequenceDataset(Dataset):
    def __init__(self, n_recs: int = 4):
        rng = np.random.default_rng(Config.SEED)
        self.items = []
        for i in range(n_recs):
            n_win = 6 + i * 4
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


def test_t12_causal_streaming_equals_offline_and_deepcopy():
    torch.manual_seed(Config.SEED)
    model = CNNCausalGRU(d_model=32, gru_hidden=32, aux_dim=2)
    model.eval()

    x = torch.randn(1, 8, Config.IN_CHANNELS, Config.SEQ_LEN)
    aux = torch.rand(1, 8, 2)

    # Chạy cả chuỗi 1 lần
    full_pred = model.predict(x, aux=aux)
    assert full_pred.shape == (1, 8)
    assert (full_pred >= 0.0).all() and (full_pred <= Config.TARGET_CAP_SEC).all()

    # Chạy streaming từng cửa sổ một có giữ hidden_state -> phải trùng khớp 100%
    model.reset_state()
    step_preds = []
    for t in range(8):
        p_t = model.predict(
            x[:, t : t + 1],
            aux=aux[:, t : t + 1],
            use_stored_state=True,
            detach_state=True,
        )
        step_preds.append(p_t)
    stream_pred = torch.cat(step_preds, dim=1)
    assert torch.allclose(stream_pred, full_pred, atol=1e-4)

    # Kiểm tra reset_state & copy.deepcopy
    model.reset_state()
    assert model.hidden_state is None
    model_copy = copy.deepcopy(model)
    assert torch.allclose(model_copy.predict(x, aux=aux), full_pred, atol=1e-5)


def test_t12_masked_padding_does_not_corrupt_batchnorm_or_outputs():
    torch.manual_seed(Config.SEED)
    # Tắt dropout để so sánh chính xác từng chữ số giữa L=6 và L=16 (chỉ kiểm tra BatchNorm + GRU)
    model_a = CNNCausalGRU(d_model=32, gru_hidden=32, dropout=0.0, aux_dim=0)
    model_b = copy.deepcopy(model_a)
    model_a.train()
    model_b.train()

    # Batch không pad (2 chuỗi độ dài 6)
    x_clean = torch.randn(2, 6, Config.IN_CHANNELS, Config.SEQ_LEN)
    mask_clean = torch.ones(2, 6, dtype=torch.bool)

    # Cùng 2 chuỗi đó nhưng thêm 10 bước pad rác rất lớn ở cuối
    x_padded = torch.cat([x_clean, torch.full((2, 10, Config.IN_CHANNELS, Config.SEQ_LEN), 999.0)], dim=1)
    mask_padded = torch.cat([mask_clean, torch.zeros(2, 10, dtype=torch.bool)], dim=1)

    torch.manual_seed(123)
    out_a = model_a(x_clean, mask=mask_clean)
    torch.manual_seed(123)
    out_b = model_b(x_padded, mask=mask_padded)

    assert torch.allclose(out_a, out_b[:, :6], atol=1e-5)
    # Thống kê BatchNorm running_mean / running_var phải trùng khớp hoàn toàn
    bn_a = model_a.encoder.net[1]
    bn_b = model_b.encoder.net[1]
    assert torch.allclose(bn_a.running_mean, bn_b.running_mean, atol=1e-6)
    assert torch.allclose(bn_a.running_var, bn_b.running_var, atol=1e-6)


def test_t12_train_and_evaluate_step_no_gradient_collapse():
    torch.manual_seed(Config.SEED)
    ds = _SyntheticSequenceDataset(n_recs=4)
    dl = DataLoader(ds, batch_size=2, shuffle=False, collate_fn=collate_sequences)

    device = torch.device("cpu")
    model = CNNCausalGRU(d_model=32, gru_hidden=32, aux_dim=2).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=5e-4)

    before = model.head[-1].weight.detach().clone()
    loss = train_one_epoch(model, dl, optimizer, device, use_aux=True, chunk_size=16)
    after = model.head[-1].weight.detach()

    assert np.isfinite(loss) and loss > 0.0
    assert not torch.equal(before, after)

    wbmae, y_true_dict, y_pred_dict = evaluate(model, dl, device, use_aux=True, chunk_size=16)
    assert np.isfinite(wbmae)
    assert len(y_true_dict) == 4
    for rid in y_true_dict:
        assert y_pred_dict[rid].shape == y_true_dict[rid].shape
        assert np.all((y_pred_dict[rid] >= 0.0) & (y_pred_dict[rid] <= Config.TARGET_CAP_SEC))
