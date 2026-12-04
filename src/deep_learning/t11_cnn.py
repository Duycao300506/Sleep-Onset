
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

    def forward(self, x: torch.Tensor) -> torch.Tensor:

        # Extract features independently from each window.
        features = self.encoder(x)

        # Generate raw regression predictions.
        predictions = self.head(features)

        # Restrict predictions to the target range.
        predictions = (
            torch.sigmoid(predictions)
            * Config.TARGET_CAP_SEC
        )

        return predictions.squeeze(-1)

    @torch.no_grad()
    def predict(self, x: torch.Tensor) -> torch.Tensor:
        """
        Predict the remaining time during inference.
        """
        self.eval()
        return self.forward(x)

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
