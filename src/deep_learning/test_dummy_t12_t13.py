import torch
from t12_cnn_gru import CNNCausalGRU
from t13_sampling import build_weighted_sampler, compute_sample_weights, weighted_l1_loss


def main() -> None:
    torch.manual_seed(42)

    # Dữ liệu giả: 2 người (B=2), mỗi người 12 cửa sổ 5s (T=12), 4 kênh, 640 mẫu
    x_fake = torch.randn(2, 12, 4, 640)
    y_fake = torch.linspace(450.0, 20.0, steps=12).unsqueeze(0).repeat(2, 1)

    model = CNNCausalGRU(in_channels=4, d_model=128, gru_hidden=128)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)

    # 1. Reset trạng thái và chạy forward toàn chuỗi
    model.reset_state()
    preds = model(x_fake)
    assert preds.shape == (2, 12), f"Sai shape: {preds.shape}"

    # 2. Tính Weighted L1 Loss và chạy backward
    weights = compute_sample_weights(y_fake)
    loss = weighted_l1_loss(preds, y_fake, weights)
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()

    # 3. Kiểm tra reset_state() khi tách chuỗi thành 2 đoạn
    model.reset_state()
    out_part1 = model(x_fake[:, :6], use_stored_state=True, detach_state=True)
    model.reset_state()
    out_part2 = model(x_fake[:, 6:], use_stored_state=True, detach_state=True)
    assert out_part1.shape == (2, 6) and out_part2.shape == (2, 6)

    # 4. Kiểm tra WeightedRandomSampler
    sampler = build_weighted_sampler(weights.mean(dim=1), num_samples=4)
    sampled_idx = list(sampler)

    print("SYNTHETIC DATA TEST PASSED!")
    print("Predictions shape:", preds.shape)
    print("Sample 1 weights:", weights[0].tolist())
    print("Loss:", round(loss.item(), 4))
    print("Sampled indices:", sampled_idx)


if __name__ == "__main__":
    main()