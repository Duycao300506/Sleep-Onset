"""Đọc dataset BIDS nm000287 (Muse, BrainVision) và tạo bảng nhãn.

Cấu trúc đã kiểm tra trên bản v1.0.0:
    sub-XXX/sub-XXX_sessions.tsv  -> session_id, split, recording_duration,
                                     sample_count, n2_onset, qc_50hz_peak_channels,
                                     qc_60hz_peak_channels, qc_large_amplitude_channels
    sub-XXX/ses-YYY/eeg/sub-XXX_ses-YYY_task-sleeponset_eeg.vhdr  (float32, µV)
    sub-XXX/ses-YYY/eeg/..._events.tsv  -> onset (s) của trial_type == n2_onset
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from configs import Config

FS = Config.FS
WIN = Config.SEQ_LEN  # 640
CHANNELS = Config.CHANNEL_NAMES


def vhdr_path(root: str | Path, participant_id: str, session_id: str) -> Path:
    stem = f"{participant_id}_{session_id}_task-sleeponset"
    return Path(root) / participant_id / session_id / "eeg" / f"{stem}_eeg.vhdr"


def _n2_from_events(events_tsv: Path) -> float:
    ev = pd.read_csv(events_tsv, sep="\t", encoding="utf-8-sig")
    ev = ev[ev["trial_type"] == "n2_onset"]
    return float(ev["onset"].min()) if len(ev) else np.nan


def build_labels(root: str | Path = Config.LOCAL_DATA_DIR) -> pd.DataFrame:
    """Một dòng cho mỗi bản ghi, kèm nhãn N2, split, cờ QC và số cửa sổ trước N2."""
    root = Path(root)
    rows = []
    for sess_tsv in sorted(root.glob("sub-*/sub-*_sessions.tsv")):
        pid = sess_tsv.parent.name
        sess = pd.read_csv(sess_tsv, sep="\t", encoding="utf-8-sig")
        for r in sess.to_dict("records"):
            sid = r["session_id"]
            vh = vhdr_path(root, pid, sid)
            n2_ev = _n2_from_events(Path(str(vh).replace("_eeg.vhdr", "_events.tsv")))
            rows.append(
                dict(
                    rec_id=f"{pid}_{sid}",
                    participant_id=pid,
                    session_id=sid,
                    split=r["split"],
                    n2_onset=float(r["n2_onset"]),
                    n2_onset_events=n2_ev,
                    duration_s=float(r["recording_duration"]),
                    sample_count=int(r["sample_count"]),
                    qc_50hz=int(r["qc_50hz_peak_channels"]),
                    qc_60hz=int(r["qc_60hz_peak_channels"]),
                    qc_large_amp=int(r["qc_large_amplitude_channels"]),
                    vhdr=str(vh.relative_to(root)),
                )
            )
    df = pd.DataFrame(rows)
    if df.empty:
        raise FileNotFoundError(f"Không thấy sub-*/sub-*_sessions.tsv trong {root}")
    bad = (df["n2_onset"] - df["n2_onset_events"]).abs() > 1e-3
    if bad.any():
        raise ValueError(
            f"n2_onset lệch giữa sessions.tsv và events.tsv: {df.rec_id[bad].tolist()}"
        )
    df = df.drop(columns="n2_onset_events")
    # Cửa sổ 5 s không chồng nhau từ giây 0, kết thúc trước hoặc đúng N2.
    df["n_windows"] = np.floor(df["n2_onset"] * FS / WIN + 1e-9).astype(int)
    return df.sort_values("rec_id").reset_index(drop=True)


def read_vhdr_header(vhdr: Path) -> dict:
    """Đọc header BrainVision (chỉ cần tên kênh, đơn vị, kiểu nhị phân, fs)."""
    info = {"channels": [], "units": []}
    section = None
    for line in Path(vhdr).read_text(encoding="utf-8-sig").splitlines():
        line = line.strip()
        if line.startswith("["):
            section = line
            continue
        if not line or line.startswith(";") or "=" not in line:
            continue
        key, val = line.split("=", 1)
        if key == "DataFile":
            info["data_file"] = Path(vhdr).with_name(val)
        elif key == "NumberOfChannels":
            info["n_channels"] = int(val)
        elif key == "SamplingInterval":
            info["sfreq"] = 1e6 / float(val)
        elif key == "BinaryFormat":
            info["binary_format"] = val
        elif key == "DataOrientation":
            info["orientation"] = val
        elif section == "[Channel Infos]" and key.startswith("Ch"):
            parts = val.split(",")
            info["channels"].append(parts[0])
            info["units"].append(parts[3] if len(parts) > 3 else "µV")
    return info


_TO_UV = {"µV": 1.0, "μV": 1.0, "uV": 1.0, "mV": 1e3, "V": 1e6}


def read_recording(root: str | Path, row: dict | pd.Series, crop_to_n2: bool = True) -> np.ndarray:
    """Trả về tín hiệu float32 (4, N) đơn vị µV, đúng thứ tự TP9, AF7, AF8, TP10.

    Đọc trực tiếp file .eeg (nhanh hơn MNE khoảng 10 lần). Với ``crop_to_n2``
    chỉ giữ ``n_windows * 640`` mẫu đầu, vì phần sau N2 không bao giờ được chấm.
    """
    vh = Path(root) / row["vhdr"]
    h = read_vhdr_header(vh)
    if (
        h.get("binary_format") != "IEEE_FLOAT_32"
        or h.get("orientation", "MULTIPLEXED") != "MULTIPLEXED"
    ):
        raise NotImplementedError(f"{vh.name}: định dạng {h.get('binary_format')} chưa hỗ trợ")
    if abs(h["sfreq"] - FS) > 1e-6:
        raise ValueError(f"{vh.name}: fs={h['sfreq']} khác {FS}")
    raw = np.fromfile(h["data_file"], dtype="<f4").reshape(-1, h["n_channels"]).T
    order = [h["channels"].index(c) for c in CHANNELS]
    x = raw[order].astype(np.float32)
    for i, c in enumerate(order):
        x[i] *= _TO_UV[h["units"][c]]
    if crop_to_n2:
        x = x[:, : int(row["n_windows"]) * WIN]
    return x
