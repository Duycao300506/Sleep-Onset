import os


class Config:
    # === THÔNG SỐ TÍN HIỆU MUSE EEG ===
    FS = 128  # Tần số lấy mẫu (Hz)
    WINDOW_SEC = 5  # Độ dài mỗi cửa sổ (giây)
    SEQ_LEN = FS * WINDOW_SEC  # 640 điểm dữ liệu
    IN_CHANNELS = 4  # TP9, AF7, AF8, TP10
    CHANNEL_NAMES = ["TP9", "AF7", "AF8", "TP10"]

    # === MỤC TIÊU & THƯỚC ĐO W-bMAE ===
    TARGET_CAP_SEC = 600.0  # Chặn trần 600 giây
    BINS = [(0.0, 40.0), (40.0, 90.0), (90.0, 300.0), (300.0, 600.0)]
    BIN_WEIGHTS = [10.0, 5.0, 3.0, 1.0]

    # === CHIA TẬP & HUẤN LUYỆN ===
    SEED = 42
    N_FOLDS = 5  # 5-fold GroupKFold theo participant_id
    BATCH_SIZE = 32
    LEARNING_RATE = 1e-3
    EPOCHS = 20
    GRAD_CLIP = 1.0
    EARLY_STOP_PATIENCE = 5

    # === ĐƯỜNG DẪN DATASET LOCAL (BIDS nm000287) ===
    # Mỗi máy đặt biến môi trường SLEEP_DATA_DIR; mặc định là máy của Leader.
    LOCAL_DATA_DIR = os.environ.get(
        "SLEEP_DATA_DIR", r"C:\Users\Admin\Documents\GitHub\Interaxon2026Muse\download"
    )

    # Dữ liệu đã xử lý (labels.csv, windows/*.npz) do src.data.export tạo ra.
    PROCESSED_DIR = os.environ.get(
        "SLEEP_PROCESSED_DIR", os.path.join(os.path.dirname(LOCAL_DATA_DIR), "processed")
    )

    # === ĐƯỜNG DẪN MẶC ĐỊNH TRÊN GOOGLE COLAB ===
    COLAB_DATA_DIR = "/content/data"
    DRIVE_PROJECT_DIR = "/content/drive/MyDrive/Sleep_Onset_Project"
