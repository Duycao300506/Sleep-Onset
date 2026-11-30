import torch
import torch.nn as nn


class WindowCNNEncoder(nn.Module):
    """Trích đặc trưng từng cửa sổ 5 giây (4 kênh, 640 mẫu)."""

    def __init__(self, in_channels: int = 4, d_model: int = 128, dropout: float = 0.2):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv1d(in_channels, 32, kernel_size=15, stride=2, padding=7, bias=False),
            nn.BatchNorm1d(32),
            nn.GELU(),
            nn.MaxPool1d(kernel_size=2),

            nn.Conv1d(32, 64, kernel_size=9, stride=2, padding=4, bias=False),
            nn.BatchNorm1d(64),
            nn.GELU(),
            nn.MaxPool1d(kernel_size=2),

            nn.Conv1d(64, d_model, kernel_size=5, stride=2, padding=2, bias=False),
            nn.BatchNorm1d(d_model),
            nn.GELU(),
            nn.AdaptiveAvgPool1d(1),
            nn.Flatten(),
            nn.Dropout(dropout),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class CNNCausalGRU(nn.Module):
    """CNN + Causal GRU (chỉ nhìn quá khứ/hiện tại) có reset_state()."""

    def __init__(
        self,
        in_channels: int = 4,
        d_model: int = 128,
        gru_hidden: int = 128,
        gru_layers: int = 1,
        dropout: float = 0.2,
    ):
        super().__init__()
        self.encoder = WindowCNNEncoder(in_channels=in_channels, d_model=d_model, dropout=dropout)
        self.gru = nn.GRU(
            input_size=d_model,
            hidden_size=gru_hidden,
            num_layers=gru_layers,
            batch_first=True,
            bidirectional=False,
            dropout=dropout if gru_layers > 1 else 0.0,
        )
        self.head = nn.Sequential(
            nn.Linear(gru_hidden, 64),
            nn.GELU(),
            nn.Linear(64, 1),
        )
        self.hidden_state: torch.Tensor | None = None

    def reset_state(self) -> None:
        """Xóa trạng thái nhớ của GRU khi sang bản ghi/người mới."""
        self.hidden_state = None

    def forward(
        self,
        x_seq: torch.Tensor,
        use_stored_state: bool = False,
        detach_state: bool = False,
    ) -> torch.Tensor:
        bsz, seq_len, channels, win_len = x_seq.shape
        flat_x = x_seq.reshape(bsz * seq_len, channels, win_len)
        feats = self.encoder(flat_x).reshape(bsz, seq_len, -1)

        h0 = self.hidden_state if use_stored_state else None
        out_seq, h_n = self.gru(feats, h0)

        if use_stored_state:
            self.hidden_state = h_n.detach() if detach_state else h_n

        preds = self.head(out_seq).squeeze(-1)
        return torch.clamp(preds, min=0.0, max=600.0)