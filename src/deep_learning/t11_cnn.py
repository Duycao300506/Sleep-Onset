
import torch
import torch.nn as nn

from configs import Config
from src.deep_learning.t12_cnn_gru import WindowCNNEncoder


class SingleWindowCNN(nn.Module):
    """
    T11: Single-window CNN for sleep onset prediction.

    The model predicts the remaining time to the first
    N2 sleep onset without using previous EEG windows.

    Input:
        x: (batch_size, 4, 640)

    Output:
        predictions: (batch_size,)
        Remaining time in seconds within [0, 600].
    """

    def __init__(
        self,
        in_channels: int = Config.IN_CHANNELS,
        d_model: int = 128,
        dropout: float = 0.2,
    ):
        super().__init__()

        # Reuse the same CNN architecture as T12.
        self.encoder = WindowCNNEncoder(
            in_channels=in_channels,
            d_model=d_model,
            dropout=dropout,
        )

        # Convert EEG features into a scalar prediction.
        self.head = nn.Sequential(
            nn.Linear(d_model, 64),
            nn.GELU(),
            nn.Linear(64, 1),
        )
        # Khởi tạo bias gần vùng tối ưu W-bMAE (~100s) giúp hội tụ ổn định, không bão hòa ở 0s
        nn.init.constant_(self.head[-1].bias, 100.0)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Hỗ trợ cả 3D (B, C, T) lẫn 4D (B, L, C, T) mà vẫn hoàn toàn độc lập từng cửa sổ
        if x.ndim == 4:
            bsz, seq_len, channels, win_len = x.shape
            flat_x = x.reshape(bsz * seq_len, channels, win_len)
            features = self.encoder(flat_x)
            predictions = self.head(features).reshape(bsz, seq_len)
            return predictions

        # Extract features independently from each window.
        features = self.encoder(x)

        # Generate raw regression predictions (không dùng sigmoid/clamp khi train để giữ gradient).
        predictions = self.head(features)
        return predictions.squeeze(-1)

    @torch.no_grad()
    def predict(self, x: torch.Tensor) -> torch.Tensor:
        """
        Predict the remaining time during inference, clamped to [0, TARGET_CAP_SEC].
        """
        self.eval()
        return torch.clamp(self.forward(x), min=0.0, max=Config.TARGET_CAP_SEC)

    def reset_state(self) -> None:
        """
        Required for streaming compatibility.

        T11 is stateless because it does not use
        previous EEG windows.
        """
        pass


if __name__ == "__main__":

    torch.manual_seed(Config.SEED)

    model = SingleWindowCNN()

    x_fake = torch.randn(
        Config.BATCH_SIZE,
        Config.IN_CHANNELS,
        Config.SEQ_LEN,
    )

    predictions = model.predict(x_fake)

    print("=== T11: SINGLE-WINDOW CNN ===")
    print("Input shape:", x_fake.shape)
    print("Output shape:", predictions.shape)
    print("Sample predictions:", predictions[:5])

    total_params = sum(
        p.numel()
        for p in model.parameters()
        if p.requires_grad
    )

    print("Trainable parameters:", total_params)
