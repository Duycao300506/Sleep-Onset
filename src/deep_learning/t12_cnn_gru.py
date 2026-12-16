from __future__ import annotations

import torch
import torch.nn as nn

from configs import Config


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
    """CNN + Causal GRU (chỉ nhìn quá khứ/hiện tại) có reset_state().

    Cải tiến chống sập fold (fold collapse):
    - Chỉ mã hóa các cửa sổ thật (`mask == True`) qua `WindowCNNEncoder` để `BatchNorm1d`
      không bị sai lệch thống kê do vùng padding 0 ở cuối chuỗi.
    - Thêm `LayerNorm` ổn định đầu vào/đầu ra GRU (chuẩn hóa theo chiều đặc trưng, 100% nhân quả).
    - Khởi tạo bias lớp dự đoán quanh `100.0s` và **không** `clamp` trong lúc train
      (chỉ kẹp `[0, 600]` khi `predict()` hoặc `clamp_output=True`) để tránh chết gradient ở 0s.
    - Hỗ trợ thêm đặc trưng nhân quả phụ trợ (`aux`, vd. `elapsed / 600` và cờ QC `bad`).
    """

    def __init__(
        self,
        in_channels: int = Config.IN_CHANNELS,
        d_model: int = 128,
        gru_hidden: int = 128,
        gru_layers: int = 1,
        dropout: float = 0.2,
        aux_dim: int = 0,
        init_bias: float = 100.0,
    ):
        super().__init__()
        self.d_model = d_model
        self.aux_dim = aux_dim
        self.encoder = WindowCNNEncoder(in_channels=in_channels, d_model=d_model, dropout=dropout)
        self.feat_norm = nn.LayerNorm(d_model)
        self.gru = nn.GRU(
            input_size=d_model + aux_dim,
            hidden_size=gru_hidden,
            num_layers=gru_layers,
            batch_first=True,
            bidirectional=False,
            dropout=dropout if gru_layers > 1 else 0.0,
        )
        self.out_norm = nn.LayerNorm(gru_hidden)
        self.head = nn.Sequential(
            nn.Linear(gru_hidden, 64),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(64, 1),
        )
        nn.init.constant_(self.head[-1].bias, init_bias)
        self.hidden_state: torch.Tensor | None = None

    def reset_state(self) -> None:
        """Xóa trạng thái nhớ của GRU khi sang bản ghi/người mới."""
        self.hidden_state = None

    def _encode_windows(self, x_flat: torch.Tensor, chunk_size: int = 512) -> torch.Tensor:
        """Chạy WindowCNNEncoder theo cụm để tiết kiệm VRAM, tránh cụm cuối kích thước 1 lúc train."""
        n = x_flat.size(0)
        if n <= chunk_size or chunk_size <= 0:
            return self.encoder(x_flat)

        starts = list(range(0, n, chunk_size))
        if self.training and len(starts) >= 2 and (n - starts[-1]) == 1:
            # Gộp 1 mẫu lẻ cuối vào cụm trước để BatchNorm1d không báo lỗi batch size = 1
            starts.pop()

        parts = []
        for idx, start in enumerate(starts):
            end = starts[idx + 1] if idx + 1 < len(starts) else n
            parts.append(self.encoder(x_flat[start:end]))
        return torch.cat(parts, dim=0)

    def forward(
        self,
        x_seq: torch.Tensor,
        use_stored_state: bool = False,
        detach_state: bool = False,
        mask: torch.Tensor | None = None,
        aux: torch.Tensor | None = None,
        clamp_output: bool = False,
        chunk_size: int = 512,
    ) -> torch.Tensor:
        bsz, seq_len, channels, win_len = x_seq.shape

        if mask is not None:
            # Chỉ đưa cửa sổ thật qua CNN + BatchNorm1d; vị trí pad giữ 0 ở cuối chuỗi
            feats = x_seq.new_zeros((bsz, seq_len, self.d_model))
            if mask.any():
                x_valid = x_seq[mask]
                encoded_valid = self.feat_norm(self._encode_windows(x_valid, chunk_size=chunk_size))
                feats[mask] = encoded_valid.to(feats.dtype)
        else:
            flat_x = x_seq.reshape(bsz * seq_len, channels, win_len)
            feats = self.feat_norm(self._encode_windows(flat_x, chunk_size=chunk_size)).reshape(
                bsz, seq_len, -1
            )

        if self.aux_dim > 0:
            if aux is None:
                raise ValueError(
                    f"Mô hình được khởi tạo với aux_dim={self.aux_dim} nhưng không truyền `aux`."
                )
            gru_in = torch.cat([feats, aux.to(feats.dtype)], dim=-1)
        else:
            gru_in = feats

        h0 = self.hidden_state if use_stored_state else None
        out_seq, h_n = self.gru(gru_in, h0)

        if use_stored_state:
            self.hidden_state = h_n.detach() if detach_state else h_n

        preds = self.head(self.out_norm(out_seq)).squeeze(-1)
        if clamp_output:
            preds = torch.clamp(preds, min=0.0, max=Config.TARGET_CAP_SEC)
        return preds

    @torch.no_grad()
    def predict(
        self,
        x_seq: torch.Tensor,
        use_stored_state: bool = False,
        detach_state: bool = True,
        mask: torch.Tensor | None = None,
        aux: torch.Tensor | None = None,
        chunk_size: int = 512,
    ) -> torch.Tensor:
        """Suy luận trả về dự đoán đã kẹp trong [0, TARGET_CAP_SEC]."""
        self.eval()
        return self.forward(
            x_seq,
            use_stored_state=use_stored_state,
            detach_state=detach_state,
            mask=mask,
            aux=aux,
            clamp_output=True,
            chunk_size=chunk_size,
        )