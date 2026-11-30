# Hướng dẫn Phần 1: nạp dữ liệu, làm sạch và DSP (Track 03 Sleep Onset)

Nguồn đã kiểm tra: tài liệu Codabench trong repo `neural-interfaces26/2026-competition`
(`codabench/pages/competition_sleep.md`, `scientific_faq_sleep.md`), config NeuralBench
v0.4.0 `_sleep_onset_stream/config.yaml` và các file BIDS thật trên data.nemar.org (nm000287 v1.0.0).

---

## 1. Dữ liệu vào: lấy từ đâu và trông như thế nào

**Tải về** (khoảng 1.1 GB, giải nén ra `data/nm000287/`, thư mục này nằm ngoài git):

```bash
curl -L -o nm000287.zip https://data.nemar.org/nm000287/v1.0.0.zip
# hoặc: nemar dataset download nm000287
```

**Cấu trúc BIDS:**

```
participants.tsv                       participant_id, recording_count, train/test_recording_count, ...
sub-002/sub-002_sessions.tsv           session_id, split, recording_duration, sample_count,
                                       n2_onset, qc_50hz_peak_channels, qc_60hz_peak_channels,
                                       qc_large_amplitude_channels
sub-002/ses-001/eeg/
   sub-002_ses-001_task-sleeponset_eeg.vhdr / .vmrk / .eeg    BrainVision, float32, multiplexed
   sub-002_ses-001_task-sleeponset_events.tsv                 onset, duration, trial_type=n2_onset, value, sample
   sub-002_ses-001_task-sleeponset_channels.tsv               TP9, AF7, AF8, TP10, 128 Hz
   sub-002_ses-001_task-sleeponset_eeg.json                   mô tả QC tự động (50/60 Hz, biên độ lớn)
```

Các điểm cần nắm:

- Có 540 bản ghi của 203 người, chia sẵn 500 train và 40 test. Mọi người trong tập test đều có bản ghi trong train, nên tập test chỉ đo được nhóm "seen".
- **Bản ghi kéo dài qua cả thời điểm N2.** Ví dụ sub-002/ses-001 dài 630 s, N2 tại 330 s. Chỉ phần trước N2 được đưa vào mô hình.
- Nhãn `n2_onset` có ở hai nơi: `sessions.tsv` và `events.tsv`. Nên kiểm tra hai nơi khớp nhau.
- **Đơn vị:** file `.vhdr` ghi µV, còn `channels.tsv` ghi V. `mne.io.read_raw_brainvision` luôn trả về **volt**, nên phải **nhân 1e6** để ra µV như lúc chấm. Sau khi đọc, kiểm tra trung vị |x| nằm khoảng 5–100 µV.
- Thống kê trên toàn bộ 540 bản ghi: **54% có đỉnh 60 Hz, 37% có đỉnh 50 Hz, 24% có kênh biên độ lớn**. Nhiễu điện lưới vì vậy là thật, và phải notch **cả 50 lẫn 60 Hz**.
- `n2_onset`: trung vị 690 s, nhỏ nhất 60 s, lớn nhất 1500 s. Tổng cộng khoảng **81 000 cửa sổ** trước N2. 86% giá trị `n2_onset` là bội của 30 s.
- Dataset local: `Config.LOCAL_DATA_DIR`, có thể đổi bằng biến môi trường `SLEEP_DATA_DIR`.

**Đọc một bản ghi:**

```python
raw = mne.io.read_raw_brainvision(vhdr, preload=True, verbose="error")
raw.reorder_channels(["TP9", "AF7", "AF8", "TP10"])
x_uv = raw.get_data().astype("float32") * 1e6     # (4, N)
```

## 2. Cắt cửa sổ và tạo nhãn (phải giống hệt lúc chấm)

Theo config NeuralBench chính thức: `start=0, duration=5, stride=5`, `frequency: native`, `filter: null`, `notch_filter: null`, `scaler: null`, `clamp: null`, `scale_factor: 1e6` (V → µV), `cap_s: 600`.

- Các cửa sổ 5 s (640 mẫu) không chồng nhau, bắt đầu từ giây 0 và **dừng lại trước N2**, nên số cửa sổ là `floor(n2_onset / 5)`.
- Nhãn: `y = clip(n2_onset − t_end, 0, 600)`, với `t_end` là thời điểm **kết thúc** cửa sổ (theo FAQ). Cần đối chiếu một lần với đầu ra của `neuralbench eeg _sleep_onset_stream --prepare` để chắc đúng quy ước (đầu hay cuối cửa sổ).
- **Cập nhật ngày 16/11 cho tập sealed:** BTC bỏ vài phút đầu của mỗi bản ghi, và "elapsed time" được tính từ cửa sổ đầu tiên mô hình nhận được. Vì vậy khi train nên **cắt ngẫu nhiên phần đầu** (bỏ 0–300 s) để mô hình không học thuộc "thời gian kể từ lúc đeo máy".
- BTC cấm khai thác quy luật đóng gói hoặc gán nhãn thay vì EEG; điều này sẽ bị kiểm tra trong audit. Ví dụ: N2 trong file mẫu luôn tròn bội 30 s, không được dùng điều đó.

## 3. DSP: mô hình nhận tín hiệu thô, nên mọi xử lý phải nằm trong mô hình và phải nhân quả

Lúc chấm, `predict(X)` nhận đúng **(1, 4, 640) µV thô, chưa lọc**, từng cửa sổ một, theo đúng thứ tự thời gian. Hệ quả:

1. Bộ lọc nhóm dùng khi train phải được **chép y nguyên vào `submission.py`**.
2. Chỉ được dùng **lọc nhân quả**: `scipy.signal.sosfilt` hoặc `lfilter`, **giữ trạng thái `zi`** từ cửa sổ này sang cửa sổ sau và đặt lại trong `reset_state()`. **Cấm `filtfilt`** và cả `mne raw.filter()` mặc định, vì đó là lọc pha 0 dùng dữ liệu tương lai.
3. Nên dùng dạng **SOS (`sosfilt`) thay cho `lfilter(b, a)`**. Cả hai đều nhân quả, nhưng `ba` dễ mất ổn định số với tần số cắt rất thấp như 0.3 Hz ở fs 128 Hz.

**Chuỗi lọc đề xuất:**

| Khâu | Thiết kế | Lý do |
|---|---|---|
| High-pass | Butterworth bậc 2, 0.3–0.5 Hz | bỏ DC offset và trôi điện cực khô |
| Notch | `iirnotch(50, Q=30)` + `iirnotch(60, Q=30)` | 54% bản ghi có đỉnh 60 Hz, 37% có đỉnh 50 Hz |
| Low-pass | Butterworth bậc 4, 40–45 Hz | bỏ nhiễu cơ (EMG); Nyquist là 64 Hz |

```python
sos = np.vstack([butter(2, 0.3, "highpass", fs=128, output="sos"),
                 tf2sos(*iirnotch(50, 30, fs=128)),
                 tf2sos(*iirnotch(60, 30, fs=128)),
                 butter(4, 45, "lowpass", fs=128, output="sos")])
zi = sosfilt_zi(sos)[:, None, :] * x0[None, :, None]   # khởi tạo theo mẫu đầu tiên để tránh bước nhảy
y, zi = sosfilt(sos, x_window, axis=-1, zi=zi)          # gọi lặp lại cho từng cửa sổ, giữ zi
```

Cách kiểm tra (đã có trong `tests/test_env.py`): lọc từng cửa sổ có giữ `zi` phải cho **kết quả trùng** với lọc cả bản ghi bằng `sosfilt` trong một lần.

> Lưu ý về kế hoạch "lọc rồi xuất .npy" trong README: lọc trước cả bản ghi chỉ đúng khi mô hình lúc chấm cũng lọc liên tục từ cửa sổ đầu tiên. Khi đã cắt ngẫu nhiên phần đầu (mục 2), bộ lọc phải **khởi động lại tại điểm cắt**. Cách an toàn nhất là **lưu `.npy` thô (µV)** và lọc khi nạp, việc này rất rẻ. Có thể lưu thêm bản đã lọc để xem.

### 3.1 Kiểm soát chất lượng (QC) từng cửa sổ

Tính trên từng kênh, trên tín hiệu đã lọc high-pass:

| Chỉ số | Ngưỡng gợi ý | Phát hiện |
|---|---|---|
| std | < 0.5 µV | mất tiếp xúc hoặc tín hiệu phẳng |
| tỉ lệ mẫu có \|x\| > 500 µV | > 1 % | biên độ lớn (cùng ngưỡng QC của dataset) |
| peak-to-peak | > 1000 µV | cử động, điện cực bật |
| công suất 30–45 Hz / 0.5–45 Hz | > 0.5 | nhiễu cơ (nghiến răng, cử động mặt) |
| kurtosis | > 15 | gai nhọn |
| NaN/inf, mẫu lặp y hệt | > 0 | lỗi thiết bị |

Cửa sổ có **2 kênh xấu trở lên** thì đánh dấu là xấu. **Không được bỏ cửa sổ lúc chấm** vì vẫn phải trả dự đoán cho mọi cửa sổ. Thay vào đó:

- Với **feature**: giữ giá trị EMA cũ, không cập nhật bằng cửa sổ xấu; đưa thêm cờ `bad` và `n_bad` vào làm feature.
- Với **DL input**: kẹp mềm `x = 300·tanh(x/300)` và thay NaN bằng giá trị hợp lệ gần nhất trước đó.
- Thử nghiệm E2 trong kế hoạch so sánh ba lựa chọn: không làm gì, mask, clip.

### 3.2 Chuẩn hoá theo từng người mà vẫn nhân quả

Biên độ EEG khác nhau rất nhiều giữa người với người, nên nhóm unseen sẽ khó. Các lựa chọn hợp lệ:

- Chuẩn hoá chạy (running) **trong bản ghi**: Welford hoặc EMA trên log-bandpower, tức `(f − mean_so_far)/std_so_far`. Hoặc trừ đi baseline là trung bình của K cửa sổ đầu.
- **Cấm** z-score dùng mean/std của cả bản ghi (vì có dữ liệu tương lai), và cấm fit scaler trên toàn bộ dataset trước khi chia fold.
- Scaler của mô hình (StandardScaler, v.v.) **chỉ fit trên fold train**.

### 3.3 Đặc trưng phổ (dùng cho T9/T10, hoặc làm đầu vào phụ cho DL)

- Welch: `nperseg=256` (2 s, độ phân giải 0.5 Hz), `noverlap=128`, cửa sổ Hann, `detrend="constant"`, nên mỗi cửa sổ 5 s cho khoảng 4 đoạn trung bình.
- Các dải: δ 0.5–4, θ 4–8, α 8–12, σ 12–16 (spindle), β 16–30, γ 30–45 (chủ yếu là EMG, dùng làm chỉ báo nhiễu).
- Cho mỗi kênh: `log10` công suất từng dải, công suất tương đối trên 0.5–30 Hz, `log(θ/α)`, `log((δ+θ)/(α+β))`, SEF95, entropy phổ, độ dốc 1/f trong 2–30 Hz, Hjorth (mobility, complexity).
- Gộp kênh: trung bình vùng trán (AF7, AF8) và thái dương (TP9, TP10), chỉ lấy các kênh tốt. Cách này bền hơn khi một kênh hỏng.
- Ngữ cảnh nhân quả: EMA nhanh (khoảng 1 phút, α≈0.08) và EMA chậm (khoảng 5 phút, α≈0.016), độ dốc của feature trong N cửa sổ gần nhất, `elapsed_s = 5·số cửa sổ đã nhận`.
- Dấu hiệu sinh lý: khi tiến dần tới N2 thì **α giảm, θ tăng, β/EMG giảm**, và gần N2 có thể có spindle 11–16 Hz (yếu trên Muse vì không có điện cực trung tâm).

### 3.4 Kiểm tra trực quan (EDA)

- Histogram `n2_onset`, độ dài bản ghi, tỉ lệ cửa sổ rơi vào từng bin 0–40/40–90/90–300/300–600, số bản ghi của mỗi người.
- Spectrogram 0–30 Hz của vài bản ghi kèm vạch N2: kiểm tra α có giảm trước N2 không.
- Phân bố biên độ theo kênh và theo người, tỉ lệ cửa sổ xấu theo các cờ `qc_*`.

## 4. Dữ liệu ra của Phần 1 (hợp đồng bàn giao cho Phần 2 và 3)

| File | Nội dung |
|---|---|
| `labels.csv` | `rec_id, participant_id, session_id, split, n2_onset, n_windows, duration_s, qc_50hz, qc_60hz, qc_large_amp, fold` (fold = GroupKFold 5 theo participant) |
| `raw_uV_npy/{rec_id}.npy` | float32 `(4, N)` µV thô, cắt tới `floor(n2/5)*640` mẫu |
| `windows/{rec_id}.npz` (tuỳ chọn) | `X (W,4,640)`, `y (W,)`, `onset_s (W,)` |
| `features.parquet` | mỗi dòng một cửa sổ: `rec_id, participant_id, win_idx, elapsed_s, y, bad, <feature…>` |

Giao diện Dataset thống nhất: `(rec_id, participant_id, X[W,4,640], y[W])`, các cửa sổ **theo đúng thứ tự thời gian**.

**Đầu ra cuối cùng (submission):** `predict(X: tensor (1,4,640)) -> (1,)` là số giây hữu hạn, đã kẹp về [0, 600]. `reset_state()` phải xoá trạng thái của bộ lọc, EMA và GRU. Mô hình phải `copy.deepcopy` được. Toàn bộ nằm trong một file `submission.py` duy nhất cộng file weights.

## 5. Các lỗi hay gặp

1. Quên nhân 1e6 khi đọc bằng MNE, nên tín hiệu bị nhỏ đi một triệu lần.
2. Dùng `filtfilt`, `raw.filter()` mặc định, hoặc chuẩn hoá theo cả bản ghi. Tất cả đều dùng dữ liệu tương lai.
3. Cắt cửa sổ đi quá N2 hoặc lấy cửa sổ có overlap khi đánh giá.
4. Chia train/val theo cửa sổ hoặc theo bản ghi khi muốn đo nhóm unseen. Phải chia theo `participant_id`.
5. Dùng độ dài bản ghi hoặc khoảng cách tới cuối bản ghi làm feature.
6. Bộ lọc lúc train khác bộ lọc trong `submission.py`. Hãy đặt chung một hàm và test cho nó.
