"""Dataset PyTorch cho mô hình chuỗi (CNN + Causal GRU) từ dữ liệu đã xuất.

Mỗi mẫu là MỘT bản ghi (hoặc phần sau điểm cắt đầu ngẫu nhiên) theo thứ tự thời gian:

    x        float32 (L, 4, 640)  đã lọc + chuẩn hoá nhân quả từ cửa sổ đầu của mẫu
    y        float32 (L,)         giây tới N2
    w        float32 (L,)         trọng số W-bMAE chính thức, tổng = 1 trên mỗi bản ghi
                                  => sum(w * |y_hat - y|) = W-bMAE của bản ghi đó
    elapsed  float32 (L,)         giây đã trôi tính từ cửa sổ đầu tiên của mẫu
    bad      bool    (L,)         cửa sổ xấu theo QC
    mask     bool    (L,)         True ở vị trí thật (sau khi pad)

Dùng với ``collate_sequences`` để gom batch có độ dài khác nhau:

    ds = SleepSequenceDataset(PROCESSED_DIR, train_ids, train=True)
    dl = DataLoader(ds, batch_size=8, shuffle=True, collate_fn=collate_sequences)
    for b in dl:
        pred = model(b["x"].cuda())                       # (B, L)
        loss = (b["w"].cuda() * (pred - b["y"].cuda()).abs()).sum() / len(pred)
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset

from configs import Config
from src.data.dsp import NORM_ALPHA, causal_normalize

BIN_EDGES = np.array([0.0, 40.0, 90.0, 300.0, 600.0])
BIN_WEIGHTS = np.asarray(Config.BIN_WEIGHTS, dtype=np.float64)


def load_labels(processed_dir: str | Path = Config.PROCESSED_DIR) -> pd.DataFrame:
    return pd.read_csv(Path(processed_dir) / "labels.csv")


def wbmae_weights(y: np.ndarray) -> np.ndarray:
    """Trọng số mỗi cửa sổ sao cho sum(w * |err|) == W-bMAE chính thức của bản ghi.

    Bin [lo, hi) với bin cuối đóng ở 600; chỉ các bin có mặt mới được tính.
    """
    b = np.digitize(y, BIN_EDGES[1:-1], right=False)
    present, counts = np.unique(b, return_counts=True)
    n = dict(zip(present, counts, strict=True))
    denom = BIN_WEIGHTS[present].sum()
    return np.array([BIN_WEIGHTS[k] / (n[k] * denom) for k in b], dtype=np.float32)


class WindowStore:
    """Nạp ``windows/{rec_id}.npz`` một lần rồi giữ trong RAM (~420 MB float16)."""

    def __init__(
        self, processed_dir: str | Path = Config.PROCESSED_DIR, rec_ids=None, preload: bool = True
    ):
        self.dir = Path(processed_dir) / "windows"
        self._cache: dict[str, dict] = {}
        if preload and rec_ids is not None:
            for r in rec_ids:
                self[r]

    def __getitem__(self, rec_id: str) -> dict:
        if rec_id not in self._cache:
            with np.load(self.dir / f"{rec_id}.npz") as z:
                self._cache[rec_id] = {k: z[k] for k in ("X", "y", "onset_s", "bad")}
        return self._cache[rec_id]


class SleepSequenceDataset(Dataset):
    """Một mẫu = một bản ghi (chuỗi cửa sổ theo thời gian).

    Khi ``train=True``: bỏ ngẫu nhiên 0..``max_drop_s`` giây đầu (giống tập sealed đã
    bỏ vài phút đầu, theo cập nhật 16/11), và giữ tối đa ``max_len`` cửa sổ cuối
    (gần N2, nơi trọng số metric lớn nhất). Khi ``train=False``: giữ nguyên cả chuỗi.
    Chuẩn hoá chạy được tính lại từ cửa sổ đầu của mẫu, đúng như lúc suy luận.
    """

    def __init__(
        self,
        processed_dir: str | Path = Config.PROCESSED_DIR,
        rec_ids=None,
        train: bool = True,
        max_drop_s: float = 300.0,
        max_len: int | None = 240,
        normalize: bool = True,
        norm_alpha: float = NORM_ALPHA,
        min_len: int = 6,
        store: WindowStore | None = None,
        seed: int = Config.SEED,
    ):
        labels = load_labels(processed_dir)
        if rec_ids is not None:
            labels = labels[labels.rec_id.isin(set(rec_ids))]
        labels = labels[labels.n_windows >= 1]
        self.rec_ids = labels.rec_id.tolist()
        self.n_windows = dict(zip(labels.rec_id, labels.n_windows, strict=True))
        self.store = store or WindowStore(processed_dir, self.rec_ids)
        self.train, self.max_drop_s, self.max_len = train, max_drop_s, max_len
        self.normalize, self.norm_alpha, self.min_len = normalize, norm_alpha, min_len
        self.rng = np.random.default_rng(seed)

    def __len__(self) -> int:
        return len(self.rec_ids)

    def _crop(self, n: int) -> tuple[int, int]:
        start = 0
        if self.train:
            max_drop = min(int(self.max_drop_s // Config.WINDOW_SEC), max(n - self.min_len, 0))
            start = int(self.rng.integers(0, max_drop + 1)) if max_drop > 0 else 0
            if self.max_len and n - start > self.max_len:
                start = n - self.max_len
        return start, n

    def __getitem__(self, i: int) -> dict:
        rec_id = self.rec_ids[i]
        d = self.store[rec_id]
        s, e = self._crop(len(d["y"]))
        X = d["X"][s:e].astype(np.float32)
        bad = d["bad"][s:e]
        if self.normalize:
            X, _ = causal_normalize(X, bad, self.norm_alpha)
        y = d["y"][s:e]
        return dict(
            rec_id=rec_id,
            x=torch.from_numpy(X),
            y=torch.from_numpy(y.copy()),
            w=torch.from_numpy(wbmae_weights(y)),
            elapsed=torch.arange(1, e - s + 1, dtype=torch.float32) * Config.WINDOW_SEC,
            bad=torch.from_numpy(bad.copy()),
        )


def collate_sequences(batch: list[dict]) -> dict:
    """Pad các chuỗi về cùng độ dài L_max; ``mask`` đánh dấu vị trí thật.

    Pad ở CUỐI chuỗi nên GRU nhân quả không bị ảnh hưởng ở các vị trí thật.
    """
    L = max(len(b["y"]) for b in batch)
    B = len(batch)
    C, T = batch[0]["x"].shape[1:]
    out = dict(
        x=torch.zeros(B, L, C, T),
        y=torch.zeros(B, L),
        w=torch.zeros(B, L),
        elapsed=torch.zeros(B, L),
        bad=torch.zeros(B, L, dtype=torch.bool),
        mask=torch.zeros(B, L, dtype=torch.bool),
        rec_id=[b["rec_id"] for b in batch],
    )
    for k, b in enumerate(batch):
        n = len(b["y"])
        for key in ("x", "y", "w", "elapsed", "bad"):
            out[key][k, :n] = b[key]
        out["mask"][k, :n] = True
    return out
