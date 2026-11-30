"""Phần 1: đọc BIDS, DSP nhân quả, QC, xuất dữ liệu và Dataset cho DL.

- bids.py     đọc sessions.tsv / BrainVision -> labels, tín hiệu µV
- folds.py    StratifiedGroupKFold theo participant_id
- dsp.py      lọc nhân quả, QC, kẹp mềm, chuẩn hoá chạy, StreamingPreprocessor
- export.py   python -m src.data.export -> labels.csv + windows/*.npz
- dataset.py  SleepSequenceDataset + collate_sequences cho CNN + GRU
"""
