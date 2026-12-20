# Sleep Onset Prediction (Muse 4-Channel EEG — Track 03)

Dự đoán **thời gian còn lại đến thời điểm bắt đầu giấc ngủ N2** theo công thức `clip(n2_onset - t_end, 0, 600)` (giây) từ tín hiệu EEG băng đeo trán Muse 4 kênh (`TP9, AF7, AF8, TP10`, tần số `128 Hz`, cửa sổ `5 giây = 640 mẫu` không chồng lấn) trên tập dữ liệu BIDS `nm000287` (**540 bản ghi** = `500 train` + `40 test`, **203 người**, **80.975 cửa sổ**).

---

## 1. Kiến trúc & Nguyên tắc chống rò rỉ dữ liệu

Mọi khâu xử lý tín hiệu, trích đặc trưng và suy luận đều tuân thủ nghiêm ngặt chuẩn **streaming nhân quả** của Track 03 / NeuralBench:

1. **100% Nhân quả (Causal-only):**
   - Lọc IIR thuận chiều bằng SOS (`scipy.signal.sosfilt` giữ trạng thái `zi` giữa các cửa sổ): High-pass `0.5 Hz` → Notch `50 Hz` & `60 Hz` (`Q=30`) → Low-pass `45 Hz`.
   - Kiểm soát chất lượng từng cửa sổ (QC: phẳng, biên độ `>500 µV`, peak-to-peak `>1000 µV`, tỉ số EMG 30–45 Hz, kurtosis, NaN/inf) + kẹp mềm `300·tanh(x/300)` + chuẩn hóa chạy `RunningNormalizer` (EMA biên độ MAD, không cập nhật trên cửa sổ xấu).
   - **Cấm tuyệt đối:** `filtfilt`, `mne.filter` pha 0, Bi-LSTM/GRU 2 chiều, chuẩn hóa theo toàn bộ bản ghi hoặc dùng độ dài bản ghi làm đặc trưng.
2. **Đánh giá trung thực trên người lạ (`Unseen Sleepers`):**
   - Toàn bộ Baseline (T8–T10) và Deep Learning (T11–T12) chấm trên **cùng 1 bộ 5-fold `StratifiedGroupKFold` theo `participant_id`** trong `data/processed/labels.csv` (đồng bộ qua `src/eval/cv.py`, không người nào xuất hiện ở cả train và val).
   - Tập `official_test_seen` (40 bản ghi) được đánh giá bổ sung (trung bình 5 fold đối với DL).
3. **Bền vững với tập Sealed:** Khi huấn luyện DL (`SleepSequenceDataset`), cắt bỏ ngẫu nhiên `0–300s` đầu bản ghi và tính lại `RunningNormalizer` + `elapsed` từ điểm cắt.
4. **Thước đo chính thức (`W-bMAE`):** Trung bình có trọng số `10 / 5 / 3 / 1` trên 4 bin `[0, 40) / [40, 90) / [90, 300) / [300, 600]` giây (tính trên từng bản ghi rồi lấy trung bình đều).

---

## 2. Kết quả thực nghiệm (cùng bộ 5-Fold `labels.csv`)

> Thước đo chính là **W-bMAE (giây, càng THẤP càng tốt)**. Toàn bộ số liệu chi tiết 24 cột, bảng tổng hợp [`reports/final_leaderboard.csv`](reports/final_leaderboard.csv), phân tích 4 bin [`reports/bin_mae_summary.csv`](reports/bin_mae_summary.csv) và 6 biểu đồ tiếng Anh đều nằm trong thư mục [`reports/`](reports/).

| Giai đoạn | Mô hình | 5-Fold Unseen W-bMAE (s) | Official Test Seen (s) | Pearson *r* (Unseen / Seen) | Tham số |
| :--- | :--- | :---: | :---: | :---: | :---: |
| T8 (Điểm sàn) | `Median` | `319.64 ± 2.00` | `321.34` | `-0.02 / —` | `1` |
| T8 (Điểm sàn) | `Prior-elapsed` | `148.34 ± 6.47` | `169.06` | `0.41 / 0.34` | `1` |
| T8 (Điểm sàn) | `OptConst_WbMAE` | `62.09 ± 0.33` | `60.74` | `— / —` | `1` |
| T10 (Tuyến tính) | `Ridge_EEG_only` | `57.90 ± 2.96` | `59.67` | `0.45 / 0.46` | `68` |
| T10 (Tuyến tính) | `Ridge_EEG_plus_elapsed` | `58.19 ± 2.90` | `59.78` | `0.48 / 0.49` | `69` |
| T11 (DL không ngữ cảnh) | `T11_SingleWindowCNN` | `54.22 ± 1.76` | `53.31` | `0.31 / 0.51` | `70,081` |
| T10 (Cây + EMA) | `LightGBM_EEG_only` | `49.44 ± 2.71` | `54.53` | `0.39 / 0.30` | `3,750` |
| T10 (Cây + EMA) | `LightGBM_EEG_plus_elapsed` | `49.11 ± 2.58` | `54.35` | `0.41 / 0.35` | `3,750` |
| T12 (DL chuỗi thuần EEG) | `T12_CNNCausalGRU_EEG_only` | `46.70 ± 2.10` | `45.95` | `0.45 / 0.65` | `169,665` |
| **T12 (DL chuỗi + aux)** | **`T12_CNNCausalGRU_aux`** | **`44.10 ± 0.96`** | **`43.75`** | **`0.57 / 0.70`** | **`170,433`** |
| **Ensemble OOF (Nested CV)** | **`Ensemble_T12_plus_LightGBM`** | **`43.60 ± 0.85`** | — | **`0.59 / —`** | **`174,183`** |

**Điểm nổi bật từ nghiên cứu Ablation:**
- **Hiệu quả của ngữ cảnh chuỗi nhân quả:** Cùng bộ mã hóa 1D-CNN, mô hình đơn cửa sổ `T11` đạt `54.22s`, nhưng khi nối thêm **Causal GRU** (`T12_EEG_only`, không dùng `elapsed`) sai số giảm ngay **−7.52s** xuống **`46.70s`**, vượt cả `LightGBM (EEG + elapsed)` (`49.11s`).
- **Hiệu quả của đặc trưng phụ trợ nhân quả (`elapsed/600` + cờ QC `bad`):** `T12_CNNCausalGRU_aux` tiếp tục giảm thêm **−2.60s** xuống **`44.10 ± 0.96s`** (ổn định đều cả 5 fold: `44.32 / 42.94 / 43.28 / 45.08 / 44.89`) và đạt **`43.75s`** trên 40 bản ghi `official_test_seen`.
- **Sự bổ trợ giữa Deep Learning & GBDT:** Trộn tuyến tính `0.75·T12 + 0.25·LightGBM` (kiểm chứng Nested 5-Fold CV chống rò rỉ tham số $\alpha$) tiếp tục hạ W-bMAE xuống **`43.60 ± 0.85s`** và nâng Pearson *r* lên **`0.59`**.

**Các biểu đồ kết quả tiếng Anh trong [`reports/`](reports/):**
- [`fig1_model_comparison.png`](reports/fig1_model_comparison.png) — So sánh W-bMAE toàn cảnh T8 → T12 và phóng to Unseen vs. Seen.
- [`fig2_oof_countdown_curves.png`](reports/fig2_oof_countdown_curves.png) — Đường cong *Predicted vs. True time-to-N2* trên 4 buổi ngủ tiêu biểu.
- [`fig3_bin_mae_analysis.png`](reports/fig3_bin_mae_analysis.png) — Phân tích MAE & đóng góp trọng số theo 4 bin `10/5/3/1`.
- [`fig4_ensemble_blend.png`](reports/fig4_ensemble_blend.png) — Đường cong pha trộn Ensemble OOF (`T12 + LightGBM`).
- [`t10_feature_importance.png`](reports/t10_feature_importance.png) — Top 15 đặc trưng sóng não quan trọng nhất (LightGBM).
- [`demo_countdown.png`](reports/demo_countdown.png) — Kết quả chạy Demo Streaming thực tế trên `sub-114_ses-002` (`W-bMAE = 34.51s`, `8.6 ms/window` trên CPU).

---

## 3. Tải dữ liệu & Trọng số đã huấn luyện

Do giới hạn dung lượng của GitHub, toàn bộ dữ liệu EEG và file trọng số mô hình không lưu trực tiếp trong repo mà được cung cấp qua 2 nguồn dưới đây:

### A. Chạy thử Demo nhanh (~5 MB — khuyến nghị cho giảng viên / kiểm tra nhanh)
Tải sẵn trọng số 5-fold T12 và 1 bản ghi EEG mẫu từ Google Drive công khai của nhóm:
- **Google Drive (Weights + Sample Recording):** https://drive.google.com/drive/folders/1WzON_tTR86YfMh2S1UsXbtOlcmz5tRGX?usp=sharing
  - `submission_weights.pt` (~3.4 MB): trọng số đã gộp 5 fold của mô hình tốt nhất `T12_CNNCausalGRU_aux` (`44.10s` Unseen / `43.75s` Seen).
  - `sample_sub-114_ses-002.zip` (~1–2 MB): 1 bản ghi test thật (gồm `.vhdr`, `.eeg`, `.vmrk`, `_events.tsv`).

Sau khi tải về, đặt `submission_weights.pt` vào thư mục `checkpoints/` và giải nén `sample_sub-114_ses-002.zip` vào `sample_recording/`, rồi chạy ngay 1 lệnh Demo thời gian thực:
```bash
python submission.py --demo --vhdr sample_recording/sub-114_ses-002_task-sleeponset_eeg.vhdr --checkpoints checkpoints/submission_weights.pt --delay 0.03
```

### B. Tải toàn bộ bộ dữ liệu gốc BIDS `nm000287` (~1.1 GB — nếu muốn chạy lại toàn bộ pipeline từ đầu)
Bộ dữ liệu chính thức công khai trên **NEMAR** (`nm000287`, 540 bản ghi, 203 người):
- **Trang dataset chính thức:** https://nemar.org/dataexplorer/detail?dataset_id=nm000287
- **Cách 1 — Tải file nén `.zip` trực tiếp (1.1 GB, đơn giản nhất):**
  - Link tải trực tiếp: https://data.nemar.org/nm000287/v1.0.0.zip
  ```bash
  curl -L -o nm000287.zip https://data.nemar.org/nm000287/v1.0.0.zip
  ```
- **Cách 2 — NEMAR CLI *(khuyến nghị)*:**
  ```bash
  nemar dataset download nm000287
  ```
- **Cách 3 — DataLad:**
  ```bash
  datalad clone https://github.com/nemarDatasets/nm000287 nm000287
  cd nm000287 && datalad get .
  ```
- **Cách 4 — git-annex:**
  ```bash
  git clone https://github.com/nemarDatasets/nm000287 nm000287
  cd nm000287 && git annex get .
  ```

Giải nén bộ dữ liệu ra một thư mục (vd. `data/nm000287/`) rồi truyền đường dẫn đó vào tham số `--bids` / `--data_dir` ở Mục 6.

---

## 4. Cấu trúc thư mục

```text
Sleep-Onset/
├── configs.py                     # Tham số toàn cục (FS=128, SEQ_LEN=640, BINS, BIN_WEIGHTS, ...)
├── submission.py                  # Đóng gói Track 03 (StreamingPreprocessor + 5-fold T12) & Demo CLI
├── docs/
│   └── HUONG_DAN_DSP_DATA.md      # Tài liệu chuẩn dữ liệu BIDS nm000287 & DSP nhân quả
├── src/
│   ├── data/                      # Phần 1: Đọc BIDS, DSP nhân quả, QC, 5-fold, Export & Dataset
│   │   ├── bids.py                # Đọc BrainVision (.vhdr/.eeg) & kiểm tra nhãn n2_onset
│   │   ├── dsp.py                 # CausalFilter (SOS), window_qc, RunningNormalizer, StreamingPreprocessor
│   │   ├── folds.py               # StratifiedGroupKFold 5-fold theo participant_id
│   │   ├── export.py              # Xuất data/processed/ (labels.csv + windows/*.npz)
│   │   └── dataset.py             # WindowStore, SleepSequenceDataset (cắt đầu 0-300s), wbmae_weights
│   ├── baseline/                  # Phần 2: Baseline T8–T10
│   │   ├── t8_dummy.py            # Median, Prior-elapsed, OptConst_WbMAE
│   │   ├── t9_features.py         # 68 đặc trưng Welch PSD + Hjorth + Asymmetry + Causal EMA 1m/3m
│   │   └── t10_ridge_gbm.py       # Ridge & LightGBM tối ưu W-bMAE
│   ├── deep_learning/             # Phần 3: Deep Learning T11–T13
│   │   ├── t11_cnn.py             # SingleWindowCNN (1D-CNN đơn cửa sổ không ngữ cảnh)
│   │   ├── t12_cnn_gru.py         # CNNCausalGRU (mask-aware BN, LayerNorm, aux, reset_state)
│   │   ├── t13_sampling.py        # Weighted L1 Loss & WeightedRandomSampler (10/5/3/1)
│   │   ├── train_t11.py           # Huấn luyện 5-fold T11
│   │   └── train.py               # Huấn luyện 5-fold T12 (SmoothL1, warmup + cosine LR, early stopping)
│   └── eval/                      # Đánh giá & trực quan hóa dùng chung
│       ├── cv.py                  # Chia & đồng bộ 5-fold chống rò rỉ participant_id
│       ├── wbmae.py               # W-bMAE chính thức (10/5/3/1) & bảng 24 cột chuẩn
│       └── plot_results.py        # Gộp leaderboard, vẽ biểu đồ báo cáo tiếng Anh & thử Ensemble OOF
├── reports/                       # Bảng điểm CSV (T8, T10, T11, T12, Ensemble) & 6 biểu đồ tiếng Anh
└── tests/                         # Unit test tự động chạy trên GitHub Actions CI
```

---

## 5. Cài đặt môi trường

```bash
pip install -r requirements.txt
# Tùy chọn cho dev/test:
pip install -r requirements-dev.txt
```

Kiểm tra nhanh môi trường & chạy toàn bộ unit test (chạy được ngay không cần tải dữ liệu):

```bash
ruff check .
pytest
```
*(Nếu máy có GPU NVIDIA nhưng đang cài PyTorch bản CPU, chạy `pytest -k "not test_gpu_if_present"`.)*

---

## 6. Hướng dẫn chạy toàn bộ pipeline

### Bước 1 — Tiền xử lý dữ liệu BIDS (`src/data/export.py`)
```bash
python -m src.data.export --bids "<đường_dẫn_nm000287>" --out data/processed --jobs 8
```

### Bước 2 — Chạy Baseline (T8, T9, T10)
```bash
python -m src.baseline.t8_dummy --data_dir "<đường_dẫn_nm000287>" --out_dir reports
python -m src.baseline.t9_features --data_dir "<đường_dẫn_nm000287>"
python -m src.baseline.t10_ridge_gbm --features_file data_cache/eeg_features.csv.gz --out_dir reports
```

### Bước 3 — Huấn luyện Deep Learning (T11 & T12)
```bash
# T11: Single-Window 1D-CNN (không ngữ cảnh)
python -m src.deep_learning.train_t11 --processed_dir data/processed --epochs 20 --batch_size 8 --save_dir checkpoints/t11 --out_dir reports

# T12: CNN + Causal GRU (có aux: elapsed/600 & cờ QC bad) — mô hình chính
python -m src.deep_learning.train --processed_dir data/processed --epochs 25 --batch_size 8 --save_dir checkpoints --out_dir reports

# T12 Ablation: CNN + Causal GRU thuần EEG (--no_aux, lưu riêng tránh ghi đè)
python -m src.deep_learning.train --processed_dir data/processed --epochs 25 --batch_size 8 --no_aux --save_dir checkpoints/t12_no_aux --out_dir outputs/t12_no_aux
```

### Bước 3b — T13: Ablation Weighted L1 Loss & Sampling
```bash
# Mỗi cấu hình một --tag riêng; ghi vào thư mục riêng để không lẫn vào leaderboard chính
python -m src.deep_learning.train --processed_dir data/processed --epochs 25 --batch_size 8 --tag l1_none   --loss l1 --weight_mode none   --save_dir checkpoints/t13 --out_dir reports/t13_ablation
python -m src.deep_learning.train --processed_dir data/processed --epochs 25 --batch_size 8 --tag l1_fixed  --loss l1 --weight_mode fixed  --save_dir checkpoints/t13 --out_dir reports/t13_ablation
python -m src.deep_learning.train --processed_dir data/processed --epochs 25 --batch_size 8 --tag l1_metric --loss l1 --weight_mode metric --save_dir checkpoints/t13 --out_dir reports/t13_ablation
python -m src.deep_learning.train --processed_dir data/processed --epochs 25 --batch_size 8 --tag l1_fixed_sampler --loss l1 --weight_mode fixed --sampler record --sampler_power 2 --save_dir checkpoints/t13 --out_dir reports/t13_ablation

# Chép cấu hình tham chiếu (Smooth L1 + metric) vào cùng thư mục rồi tổng hợp
cp reports/t12_cnn_gru_scores.csv reports/t12_oof_predictions.csv reports/t13_ablation/
python -m src.deep_learning.summarize_t13 --reports reports/t13_ablation
```
Cờ T13: `--loss {smooth_l1,l1}`, `--weight_mode {metric,fixed,none}`, `--sampler {none,record}`,
`--sampler_power`, `--max_len`, `--tag`.

### Bước 4 — Tổng hợp bảng xếp hạng, biểu đồ báo cáo & thử Ensemble OOF
```bash
python -m src.eval.plot_results --reports_dir reports --labels_csv data/processed/labels.csv
```
Đầu ra trong `reports/` *(toàn bộ nhãn/tiêu đề trên biểu đồ và đầu ra terminal đều bằng tiếng Anh)*:
- `final_leaderboard.csv` — Bảng xếp hạng tổng hợp tất cả mô hình.
- `fig1_model_comparison.png` — Bar chart so sánh W-bMAE toàn cảnh & phóng to `0–70s` (Unseen ± Std vs. Seen).
- `fig2_oof_countdown_curves.png` — Đường cong *Predicted vs. True time-to-N2* trên 4 buổi ngủ tiêu biểu.
- `fig3_bin_mae_analysis.png` & `bin_mae_summary.csv` — Phân tích MAE và đóng góp trọng số theo 4 bin `10/5/3/1`.
- `fig4_ensemble_blend.png` & `ensemble_oof_scores.csv` — Kiểm chứng Nested 5-Fold CV pha trộn `T12 + LightGBM`.
- `t10_feature_importance.png` — Tự động vẽ lại biểu đồ Top 15 đặc trưng LightGBM bằng tiếng Anh từ `t10_feature_importance.csv`.

### Bước 5 — Đóng gói trọng số & chạy Demo Streaming thời gian thực (`submission.py`)
```bash
# Demo trên 1 bản ghi mẫu đơn lẻ (tải từ Google Drive, không cần full dataset)
python submission.py --demo --vhdr sample_recording/sub-114_ses-002_task-sleeponset_eeg.vhdr --checkpoints checkpoints/submission_weights.pt --delay 0.03

# Demo trên thư mục full BIDS (tự chọn 1 bản ghi tập test & xuất biểu đồ đếm ngược PNG)
python submission.py --demo --bids_dir "<đường_dẫn_nm000287>" --checkpoints checkpoints/submission_weights.pt --delay 0.03

# Demo mô phỏng tập Sealed (cắt bỏ 120s đầu bản ghi)
python submission.py --demo --bids_dir "<đường_dẫn_nm000287>" --rec_id sub-114_ses-002 --trim_start_s 120

# Gộp 5 file t12_fold0..4_best.pt thành 1 file trọng số duy nhất
python submission.py --bundle --checkpoints checkpoints --bundle_out checkpoints/submission_weights.pt

# Chạy thử không cần tải dữ liệu hay trọng số (dữ liệu giả lập)
python submission.py --demo --synthetic --allow_random_init
```

---

## 7. Phân công nhóm & Quy tắc Git

- **Phần 1 — Data & DSP (`src/data/`, nhánh `part1-data`):** Đọc BIDS, lọc SOS nhân quả, QC, chia 5-fold và xuất `data/processed/`.
- **Phần 2 — Baseline (`src/baseline/`, nhánh `part2-baseline`):** T8 Dummy Floor, T9 Đặc trưng phổ/EMA, T10 Ridge & LightGBM.
- **Phần 3 — Deep Learning (`src/deep_learning/`, nhánh `part3-dl*`):** T11 1D-CNN, T12–T13 CNN + Causal GRU + W-bMAE loss & đóng gói `submission.py`.
- **Quy tắc bắt buộc:**
  1. Không push file nặng (`.vhdr`, `.eeg`, `.npy`, `.npz`, `.zip`, `.pt`, `data/`, `checkpoints/`, `outputs/`) lên GitHub — lưu trọng số và dữ liệu mẫu tại Google Drive chung của nhóm.
  2. Không push trực tiếp vào `main`; luôn tạo nhánh riêng, đảm bảo CI (`ruff check .` + `pytest`) xanh rồi tạo Pull Request để Leader duyệt gộp.
