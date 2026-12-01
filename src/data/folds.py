"""Chia fold theo người (participant_id) để đo khả năng tổng quát cho người lạ."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

from configs import Config


def assign_folds(
    labels: pd.DataFrame, n_folds: int = Config.N_FOLDS, seed: int = Config.SEED
) -> pd.DataFrame:
    """Thêm cột ``fold`` (0..n_folds-1). Mọi bản ghi của một người nằm cùng một fold.

    Phân tầng theo nhóm ``n2_onset`` để các fold có phân bố nhãn gần nhau.
    """
    df = labels.copy()
    strata = pd.cut(df["n2_onset"], [0, 300, 600, 900, np.inf], labels=False)
    sgkf = StratifiedGroupKFold(n_splits=n_folds, shuffle=True, random_state=seed)
    df["fold"] = -1
    for k, (_, val_idx) in enumerate(sgkf.split(df, strata, groups=df["participant_id"])):
        df.loc[df.index[val_idx], "fold"] = k
    return df


def split_fold(labels: pd.DataFrame, fold: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    """(train, val) cho một fold: val chỉ chứa người không có trong train."""
    tr, va = labels[labels["fold"] != fold], labels[labels["fold"] == fold]
    assert not set(tr.participant_id) & set(va.participant_id), "rò rỉ người giữa train và val"
    return tr, va
