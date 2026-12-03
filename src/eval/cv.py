# TV1: Chia 5-fold GroupKFold theo participant_id
"""
Mô-đun chia tập Cross-Validation chuẩn dùng chung cho toàn dự án Sleep-Onset.

Quy tắc bắt buộc:
- Chia 5-fold theo `participant_id` (số fold mặc định lấy từ `Config.N_FOLDS`)
  để đánh giá trên người lạ (unseen sleepers) và tuyệt đối tránh rò rỉ dữ liệu
  (cùng một người tham gia không bao giờ xuất hiện ở cả train và val trong cùng fold).
- Ưu tiên đồng bộ đúng bộ 5-fold từ Phần 1 (`labels.csv` / `src/data/folds.py`)
  để Phần 2 (Baseline) và Phần 3 (Deep Learning) chấm trên cùng một bộ fold,
  và tự động fallback an toàn sang `GroupKFold` khi chạy độc lập hoặc dữ liệu nhỏ.
"""

from __future__ import annotations

import argparse
import sys
from collections.abc import Iterable, Sequence
from pathlib import Path
from typing import Any

# Đảm bảo import được configs.py kể cả khi chạy trực tiếp file này
ROOT_DIR = Path(__file__).resolve().parents[2]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.model_selection import GroupKFold  # noqa: E402

from configs import Config  # noqa: E402

try:
    from src.data.folds import assign_folds as _part1_assign_folds  # noqa: E402
except ImportError:
    _part1_assign_folds = None

FoldSplit = tuple[np.ndarray, np.ndarray]


def _extract_groups(
    df: Any,
    groups: Sequence[Any] | pd.Series | np.ndarray | None,
    group_col: str,
) -> np.ndarray:
    """Trích xuất và kiểm tra tính hợp lệ của mảng `participant_id` (groups)."""
    if groups is None:
        if isinstance(df, pd.DataFrame):
            if group_col not in df.columns:
                raise ValueError(
                    f"Không tìm thấy cột nhóm '{group_col}' trong DataFrame "
                    f"(các cột hiện có: {list(df.columns)})."
                )
            groups = df[group_col]
        else:
            raise ValueError(
                "Cần truyền tham số `groups` khi đầu vào không phải pandas DataFrame."
            )

    groups_arr = np.asarray(groups)
    if groups_arr.ndim != 1:
        raise ValueError(f"`groups` phải là mảng 1 chiều, nhận được shape={groups_arr.shape}.")

    n_samples = len(df)
    if len(groups_arr) != n_samples:
        raise ValueError(
            f"Độ dài `groups` ({len(groups_arr)}) không khớp số mẫu ({n_samples})."
        )
    if n_samples == 0:
        raise ValueError("Dữ liệu đầu vào rỗng, không thể chia fold.")

    if pd.isna(groups_arr).any():
        n_missing = int(pd.isna(groups_arr).sum())
        raise ValueError(
            f"`groups` chứa {n_missing} giá trị thiếu (NaN/None). "
            "Cần làm sạch participant_id trước khi chia fold."
        )

    return groups_arr


def _resolve_labels_csv(labels_path: str | Path | None = None) -> Path | None:
    """Tìm file `labels.csv` do Phần 1 (`src.data.export`) xuất ra."""
    candidates: list[Path] = []
    if labels_path is not None:
        candidates.append(Path(labels_path))

    processed_dir = getattr(Config, "PROCESSED_DIR", None)
    if processed_dir:
        candidates.append(Path(processed_dir) / "labels.csv")

    candidates.append(ROOT_DIR / "data" / "processed" / "labels.csv")

    for path in candidates:
        if path.is_file():
            return path
    return None


def _folds_from_array(fold_values: np.ndarray) -> list[FoldSplit]:
    """Chuyển mảng nhãn fold thành danh sách các cặp `(train_idx, val_idx)`."""
    unique_folds = sorted(pd.unique(fold_values).tolist())
    all_idx = np.arange(len(fold_values), dtype=np.int64)
    folds: list[FoldSplit] = []
    for f_val in unique_folds:
        va_mask = fold_values == f_val
        folds.append((all_idx[~va_mask], all_idx[va_mask]))
    return folds


def _to_nonneg_int_folds(values: Any) -> np.ndarray | None:
    """Ép mảng nhãn fold sang int64 >= 0; trả về None nếu có NaN, số âm hoặc không nguyên."""
    numeric = pd.to_numeric(pd.Series(values), errors="coerce").to_numpy(dtype=np.float64)
    if np.isnan(numeric).any():
        return None
    if not np.all(np.isfinite(numeric)) or not np.all(numeric == np.floor(numeric)):
        return None
    fold_int = numeric.astype(np.int64)
    if np.any(fold_int < 0):
        return None
    return fold_int


def _try_folds_from_df_column(
    df: Any,
    n_splits: int,
    fold_col: str = "fold",
) -> list[FoldSplit] | None:
    """Dùng cột `fold` sẵn có trong DataFrame nếu hợp lệ và đủ `n_splits` fold."""
    if not isinstance(df, pd.DataFrame) or fold_col not in df.columns:
        return None

    fold_int = _to_nonneg_int_folds(df[fold_col].to_numpy())
    if fold_int is None or len(np.unique(fold_int)) != n_splits:
        return None

    return _folds_from_array(fold_int)


def _try_folds_from_labels_csv(
    groups_arr: np.ndarray,
    n_splits: int,
    labels_path: str | Path | None = None,
) -> list[FoldSplit] | None:
    """Ánh xạ `participant_id -> fold` từ `labels.csv` nếu phủ đủ nhóm và đủ số fold."""
    csv_path = _resolve_labels_csv(labels_path)
    if csv_path is None:
        return None

    try:
        lab = pd.read_csv(csv_path, usecols=lambda c: c in {"participant_id", "fold"})
    except (OSError, ValueError, pd.errors.EmptyDataError):
        return None

    if "participant_id" not in lab.columns or "fold" not in lab.columns:
        return None

    lab = lab.dropna(subset=["participant_id", "fold"]).copy()
    fold_num = pd.to_numeric(lab["fold"], errors="coerce")
    lab = lab[fold_num.notna() & (fold_num >= 0) & (fold_num == np.floor(fold_num))].copy()
    if lab.empty:
        return None

    lab["participant_id"] = lab["participant_id"].astype(str)
    lab["fold"] = fold_num.loc[lab.index].astype(np.int64)
    if lab.groupby("participant_id")["fold"].nunique().max() > 1:
        return None

    pid_to_fold = dict(
        zip(
            lab["participant_id"],
            lab["fold"],
            strict=True,
        )
    )
    mapped = np.asarray([pid_to_fold.get(str(g), -1) for g in groups_arr], dtype=np.int64)
    if np.any(mapped < 0) or len(np.unique(mapped)) != n_splits:
        return None

    return _folds_from_array(mapped)


def _try_folds_from_part1_stratified(
    df: Any,
    groups_arr: np.ndarray,
    n_splits: int,
    seed: int,
) -> list[FoldSplit] | None:
    """Dùng `assign_folds` (StratifiedGroupKFold) của Phần 1 ở mức bản ghi nếu khả dụng."""
    if _part1_assign_folds is None or not isinstance(df, pd.DataFrame):
        return None

    rec_col = (
        "recording_id"
        if "recording_id" in df.columns
        else ("rec_id" if "rec_id" in df.columns else None)
    )
    if rec_col is None or "n2_onset" not in df.columns:
        return None

    n2_vals = pd.to_numeric(df["n2_onset"], errors="coerce").to_numpy(dtype=np.float64)
    # `assign_folds` dùng pd.cut(..., [0, 300, 600, 900, np.inf]) nên yêu cầu n2_onset > 0 hữu hạn
    if not np.all(np.isfinite(n2_vals)) or np.any(n2_vals <= 0.0):
        return None

    rec_df = (
        pd.DataFrame(
            {
                rec_col: df[rec_col].to_numpy(),
                "participant_id": groups_arr,
                "n2_onset": n2_vals,
            }
        )
        .drop_duplicates(subset=[rec_col])
        .sort_values(rec_col)
        .reset_index(drop=True)
    )
    if rec_df["participant_id"].nunique() < n_splits:
        return None

    try:
        rec_df = _part1_assign_folds(rec_df, n_folds=n_splits, seed=seed)
    except ValueError:
        return None

    rec_to_fold = dict(zip(rec_df[rec_col], rec_df["fold"], strict=True))
    fold_int = np.asarray([rec_to_fold[r] for r in df[rec_col]], dtype=np.int64)
    if np.any(fold_int < 0) or len(np.unique(fold_int)) != n_splits:
        return None

    return _folds_from_array(fold_int)


def verify_no_group_leakage(
    folds: Sequence[FoldSplit],
    groups: Sequence[Any] | pd.Series | np.ndarray,
    require_full_oof: bool = True,
) -> None:
    """
    Kiểm tra an toàn không rò rỉ `participant_id` giữa tập train và tập validation.

    Raises:
        ValueError: Nếu phát hiện trùng chỉ số, trùng participant_id giữa train/val,
            hoặc tập validation không phủ kín dữ liệu (khi `require_full_oof=True`).
    """
    groups_arr = np.asarray(groups)
    n_samples = len(groups_arr)
    val_seen = np.zeros(n_samples, dtype=np.int64)

    for fold_idx, (tr_idx, va_idx) in enumerate(folds, start=1):
        tr_idx = np.asarray(tr_idx, dtype=np.int64)
        va_idx = np.asarray(va_idx, dtype=np.int64)

        if len(tr_idx) == 0 or len(va_idx) == 0:
            raise ValueError(f"Fold {fold_idx} có tập train hoặc val rỗng.")

        overlap_idx = np.intersect1d(tr_idx, va_idx)
        if len(overlap_idx) > 0:
            raise ValueError(
                f"Fold {fold_idx} bị trùng {len(overlap_idx)} chỉ số mẫu giữa train và val."
            )

        tr_groups = set(groups_arr[tr_idx].tolist())
        va_groups = set(groups_arr[va_idx].tolist())
        leaked_groups = tr_groups.intersection(va_groups)
        if leaked_groups:
            sample_leaked = sorted(str(g) for g in leaked_groups)[:5]
            raise ValueError(
                f"Phát hiện rò rỉ dữ liệu ở Fold {fold_idx}: "
                f"{len(leaked_groups)} participant_id xuất hiện ở cả train và val "
                f"(ví dụ: {sample_leaked})."
            )

        val_seen[va_idx] += 1

    if require_full_oof:
        if np.any(val_seen == 0):
            n_missing = int(np.sum(val_seen == 0))
            raise ValueError(
                f"Có {n_missing} mẫu không xuất hiện trong tập validation của bất kỳ fold nào."
            )
        if np.any(val_seen > 1):
            n_dup = int(np.sum(val_seen > 1))
            raise ValueError(
                f"Có {n_dup} mẫu xuất hiện trong tập validation của nhiều hơn 1 fold."
            )


def get_folds(
    df: Any,
    groups: Sequence[Any] | pd.Series | np.ndarray | None = None,
    n_splits: int = Config.N_FOLDS,
    group_col: str = "participant_id",
    y: Sequence[Any] | pd.Series | np.ndarray | None = None,
    verify: bool = True,
    sync_with_labels: bool = True,
    labels_path: str | Path | None = None,
    seed: int = Config.SEED,
) -> list[FoldSplit]:
    """
    Chia dữ liệu theo `n_splits`-fold dựa trên `participant_id`, đồng bộ toàn dự án.

    Thứ tự ưu tiên khi `sync_with_labels=True`:
        1. Nếu `df` đã có sẵn cột `fold` hợp lệ (số nguyên >= 0, đủ `n_splits` fold) thì dùng luôn.
        2. Nếu tìm thấy `labels.csv` của Phần 1 phủ đủ `participant_id`, ánh xạ `participant_id -> fold`
           để Phần 2 (Baseline) và Phần 3 (Deep Learning) chấm trên cùng một bộ fold.
        3. Nếu chưa có `labels.csv` nhưng có `src.data.folds.assign_folds`, `n2_onset > 0` và cột ID
           bản ghi (`recording_id` hoặc `rec_id`), chia bằng `StratifiedGroupKFold` của Phần 1.
        4. Fallback an toàn sang `GroupKFold(n_splits=n_splits)`.

    Trả về:
        Danh sách gồm `n_splits` tuple `(train_idx, val_idx)` là chỉ số vị trí 0-based
        (dùng trực tiếp với `df.iloc[train_idx]` và `df.iloc[val_idx]`).
    """
    if n_splits < 2:
        raise ValueError(f"`n_splits` phải >= 2, nhận được {n_splits}.")

    groups_arr = _extract_groups(df, groups=groups, group_col=group_col)
    n_unique_groups = len(np.unique(groups_arr))
    if n_unique_groups < n_splits:
        raise ValueError(
            f"Số người tham gia duy nhất ({n_unique_groups}) nhỏ hơn số fold ({n_splits})."
        )

    folds: list[FoldSplit] | None = None

    if sync_with_labels:
        # 1. Ưu tiên cột `fold` hợp lệ sẵn có trong DataFrame
        folds = _try_folds_from_df_column(df, n_splits=n_splits, fold_col="fold")

        # 2. Đồng bộ trực tiếp từ labels.csv của Phần 1
        if folds is None:
            folds = _try_folds_from_labels_csv(
                groups_arr, n_splits=n_splits, labels_path=labels_path
            )

        # 3. Chưa có labels.csv: dùng StratifiedGroupKFold (assign_folds) ở mức bản ghi
        if folds is None:
            folds = _try_folds_from_part1_stratified(
                df, groups_arr=groups_arr, n_splits=n_splits, seed=seed
            )

    # 4. Fallback an toàn sang GroupKFold chuẩn
    if folds is None:
        gkf = GroupKFold(n_splits=n_splits)
        folds = [
            (np.asarray(tr_idx, dtype=np.int64), np.asarray(va_idx, dtype=np.int64))
            for tr_idx, va_idx in gkf.split(df, y, groups=groups_arr)
        ]

    if verify:
        verify_no_group_leakage(folds, groups_arr, require_full_oof=True)

    return folds


def assign_fold_column(
    df: pd.DataFrame,
    group_col: str = "participant_id",
    n_splits: int = Config.N_FOLDS,
    fold_col: str = "fold",
    start_index: int = 0,
    sync_with_labels: bool = True,
    labels_path: str | Path | None = None,
    seed: int = Config.SEED,
) -> pd.DataFrame:
    """
    Gắn (hoặc tính lại) cột `fold` vào bản sao DataFrame (hữu ích khi xuất `labels.csv`
    ở Phần 1 hoặc chia fold cố định cho nhóm Deep Learning).

    Mặc định đánh số fold từ `0` đến `n_splits - 1` (có thể đặt `start_index=1`).
    """
    out = df.copy()
    # Bỏ cột `fold_col` cũ nếu tồn tại để tránh đọc lại nhãn fold lỗi thời khi gán mới
    work_df = out.drop(columns=[fold_col]) if fold_col in out.columns else out
    folds = get_folds(
        work_df,
        groups=work_df[group_col],
        n_splits=n_splits,
        group_col=group_col,
        sync_with_labels=sync_with_labels,
        labels_path=labels_path,
        seed=seed,
    )

    fold_ids = np.full(len(out), -1, dtype=np.int64)
    for fold_num, (_, va_idx) in enumerate(folds, start=start_index):
        fold_ids[va_idx] = fold_num

    out[fold_col] = fold_ids
    return out


def get_folds_from_column(
    df: pd.DataFrame,
    fold_col: str = "fold",
    group_col: str | None = "participant_id",
    verify: bool = True,
) -> list[FoldSplit]:
    """
    Tạo danh sách `(train_idx, val_idx)` từ cột `fold` đã được chia sẵn trong DataFrame
    (ví dụ file `labels.csv` / metadata đã làm sạch từ Phần 1).
    """
    if fold_col not in df.columns:
        raise ValueError(f"Không tìm thấy cột '{fold_col}' trong DataFrame.")

    fold_values = df[fold_col].to_numpy()
    if pd.isna(fold_values).any():
        raise ValueError(f"Cột '{fold_col}' chứa giá trị thiếu (NaN).")

    unique_folds = sorted(pd.unique(fold_values).tolist())
    if len(unique_folds) < 2:
        raise ValueError(
            f"Cột '{fold_col}' phải có ít nhất 2 giá trị fold khác nhau, nhận được {unique_folds}."
        )

    folds = _folds_from_array(fold_values)

    if verify and group_col is not None and group_col in df.columns:
        verify_no_group_leakage(folds, df[group_col], require_full_oof=True)

    return folds


def summarize_folds(
    df: pd.DataFrame,
    folds: Iterable[FoldSplit] | None = None,
    group_col: str = "participant_id",
    recording_col: str = "recording_id",
    target_col: str = "y",
    n_splits: int = Config.N_FOLDS,
) -> pd.DataFrame:
    """
    Tạo bảng thống kê chi tiết từng fold (số mẫu, số người, số buổi ngủ,
    phân bố mục tiêu và kiểm tra rò rỉ participant_id).
    """
    if folds is None:
        fold_list = get_folds(df, groups=df[group_col], n_splits=n_splits, group_col=group_col)
    else:
        fold_list = list(folds)

    groups_arr = np.asarray(df[group_col])
    rec_col = (
        recording_col
        if recording_col in df.columns
        else ("rec_id" if "rec_id" in df.columns else None)
    )
    has_target = target_col in df.columns
    recs_arr = np.asarray(df[rec_col]) if rec_col is not None else None
    y_arr = (
        pd.to_numeric(df[target_col], errors="coerce").to_numpy(dtype=np.float64)
        if has_target
        else None
    )

    rows = []
    for fold_idx, (tr_idx, va_idx) in enumerate(fold_list, start=1):
        tr_groups = set(groups_arr[tr_idx].tolist())
        va_groups = set(groups_arr[va_idx].tolist())
        row: dict[str, Any] = {
            "fold": fold_idx,
            "n_train_samples": int(len(tr_idx)),
            "n_val_samples": int(len(va_idx)),
            "n_train_participants": int(len(tr_groups)),
            "n_val_participants": int(len(va_groups)),
            "n_leaked_participants": int(len(tr_groups.intersection(va_groups))),
        }
        if recs_arr is not None:
            row["n_train_recordings"] = int(len(np.unique(recs_arr[tr_idx])))
            row["n_val_recordings"] = int(len(np.unique(recs_arr[va_idx])))
        if y_arr is not None:
            y_va = y_arr[va_idx]
            row["val_y_mean"] = float(np.nanmean(y_va))
            row["val_y_median"] = float(np.nanmedian(y_va))
        rows.append(row)

    return pd.DataFrame(rows)


def _run_self_test() -> None:
    """Kiểm tra nhanh logic chia fold và chống rò rỉ trên dữ liệu giả lập."""
    rng = np.random.default_rng(Config.SEED)
    records = []
    for p_idx in range(1, 26):
        pid = f"demo-{p_idx:03d}"
        n_sessions = int(rng.integers(1, 4))
        for s_idx in range(1, n_sessions + 1):
            rid = f"{pid}_ses-{s_idx:02d}"
            n_win = int(rng.integers(10, 40))
            n2_onset = float(n_win * Config.WINDOW_SEC)
            elapsed = np.arange(1, n_win + 1, dtype=np.float64) * float(Config.WINDOW_SEC)
            y = np.clip(n2_onset - elapsed, 0.0, Config.TARGET_CAP_SEC)
            for e_val, y_val in zip(elapsed, y, strict=True):
                records.append(
                    {
                        "participant_id": pid,
                        "recording_id": rid,
                        "n2_onset": n2_onset,
                        "elapsed_time": e_val,
                        "y": y_val,
                    }
                )

    demo_df = pd.DataFrame(records)
    folds = get_folds(
        demo_df,
        groups=demo_df["participant_id"],
        n_splits=Config.N_FOLDS,
        sync_with_labels=False,
    )
    summary = summarize_folds(demo_df, folds=folds)

    tagged_df = assign_fold_column(demo_df, n_splits=Config.N_FOLDS, sync_with_labels=False)
    folds_from_col = get_folds_from_column(tagged_df)
    assert len(folds) == len(folds_from_col) == Config.N_FOLDS
    for (tr1, va1), (tr2, va2) in zip(folds, folds_from_col, strict=True):
        assert np.array_equal(tr1, tr2) and np.array_equal(va1, va2)

    print(f"=== SELF-TEST {Config.N_FOLDS}-FOLD GROUPKFOLD (KHÔNG RÒ RỈ PARTICIPANT) ===")
    print(summary.round(2).to_string(index=False))
    print("\nOK: Kiểm tra hoàn tất, không phát hiện rò rỉ participant_id.")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Chia 5-fold theo participant_id cho dự án Sleep-Onset."
    )
    parser.add_argument(
        "--meta_path",
        type=Path,
        default=None,
        help="Đường dẫn tới file metadata (.csv hoặc .parquet) chứa cột participant_id. "
        "Nếu bỏ trống sẽ chạy self-test trên dữ liệu giả lập.",
    )
    parser.add_argument(
        "--group_col",
        type=str,
        default="participant_id",
        help="Tên cột nhóm (mặc định: participant_id).",
    )
    parser.add_argument(
        "--n_splits",
        type=int,
        default=Config.N_FOLDS,
        help=f"Số fold (mặc định: {Config.N_FOLDS}).",
    )
    parser.add_argument(
        "--only_train_split",
        action="store_true",
        help="Nếu file có cột `split`, chỉ chia fold trên các dòng có split == 'train'.",
    )
    parser.add_argument(
        "--no_sync_labels",
        action="store_true",
        help="Bỏ qua đồng bộ từ labels.csv/StratifiedGroupKFold, ép dùng GroupKFold thuần.",
    )
    parser.add_argument(
        "--labels_path",
        type=Path,
        default=None,
        help="Tùy chọn: đường dẫn file labels.csv của Phần 1 để đồng bộ fold.",
    )
    parser.add_argument(
        "--out_path",
        type=Path,
        default=None,
        help="Tùy chọn: đường dẫn lưu file đã gắn thêm cột `fold` (.csv hoặc .parquet).",
    )
    args = parser.parse_args()

    if args.meta_path is None:
        _run_self_test()
        return

    if not args.meta_path.exists():
        raise FileNotFoundError(f"Không tìm thấy file: {args.meta_path}")

    df = (
        pd.read_parquet(args.meta_path)
        if args.meta_path.suffix == ".parquet"
        else pd.read_csv(args.meta_path)
    )
    if args.only_train_split and "split" in df.columns:
        df = df[df["split"] == "train"].reset_index(drop=True)

    df_with_folds = assign_fold_column(
        df,
        group_col=args.group_col,
        n_splits=args.n_splits,
        fold_col="fold",
        start_index=0,
        sync_with_labels=not args.no_sync_labels,
        labels_path=args.labels_path,
    )
    folds = get_folds_from_column(df_with_folds, fold_col="fold", group_col=args.group_col)
    summary = summarize_folds(df_with_folds, folds=folds, group_col=args.group_col)

    print(f"=== THỐNG KÊ {args.n_splits}-FOLD CV ({args.meta_path}) ===")
    print(summary.round(2).to_string(index=False))

    if args.out_path is not None:
        args.out_path.parent.mkdir(parents=True, exist_ok=True)
        if args.out_path.suffix == ".parquet":
            df_with_folds.to_parquet(args.out_path, index=False)
        else:
            df_with_folds.to_csv(args.out_path, index=False)
        print(f"\n-> Đã lưu file kèm cột `fold`: {args.out_path}")


if __name__ == "__main__":
    main()
