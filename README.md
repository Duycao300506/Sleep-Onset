# Sleep Onset Prediction (Muse 4-Channel EEG)

Dự đoán thời gian còn lại đến thời điểm bắt đầu ngủ N2 (`clip(first_N2 - t, 0, 600)`) từ tín hiệu EEG 4 kênh (`TP9, AF7, AF8, TP10`, 128 Hz, cửa sổ 5 giây không gối đầu).

## 1. Phân công 3 nhóm (6 thành viên) & Nhánh GitHub
* **Phần 1 — Xử lý dữ liệu (`src/data/`, nhánh `part1-data`):**
  * Gom bảng nhãn `labels.csv` (`n2_onset`), chia 5-fold GroupKFold theo `participant_id`.
  * Lọc nhiễu **nhân quả (`lfilter`)**, xuất file `.npy` nén `.zip` lên Google Drive chung.
* **Phần 2 — Baseline (`src/baseline/`, nhánh `part2-baseline`):**
  * `T8`: Median & Prior-elapsed (điểm sàn không dùng EEG).
  * `T9–T10`: Trích xuất log-bandpower (Delta, Theta, Alpha, Sigma, Beta), tỷ lệ Alpha/Theta, causal EMA + `elapsed_time` -> Ridge & GBM.
* **Phần 3 — Deep Learning (`src/deep_learning/`, nhánh `part3-dl`):**
  * `T11`: 1D-CNN / EEGNet từng window (mốc DL không ngữ cảnh).
  * `T12–T13`: CNN + Causal GRU (có `reset_state()`) + Weighted L1 Loss & Sampling (trọng số 10/5/3/1).

## 2. Quy tắc bắt buộc (Tránh lỗi rò rỉ dữ liệu & lỗi Git)
1. **Không dùng tương lai:** Cấm dùng `filtfilt`, Bi-LSTM, chuẩn hóa trên toàn bản ghi hoặc độ dài bản ghi làm feature.
2. **Đánh giá trên người lạ:** Bắt buộc chấm điểm bằng 5-fold GroupKFold theo `participant_id` (tập test 40 file có sẵn chỉ đo được *seen sleepers*).
3. **Không push file nặng lên GitHub:** Toàn bộ `.vhdr`, `.npy`, `.zip`, `.pt` lưu tại Google Drive chung của nhóm.
4. **Không push trực tiếp vào `main`:** Code trên nhánh riêng rồi tạo Pull Request để Leader duyệt gộp.

