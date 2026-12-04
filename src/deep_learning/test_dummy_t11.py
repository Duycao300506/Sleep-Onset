
import copy

import torch
import torch.nn as nn

from configs import Config
from src.deep_learning.t11_cnn import SingleWindowCNN


def test_forward():

    model = SingleWindowCNN()

    x = torch.randn(
        Config.BATCH_SIZE,
        Config.IN_CHANNELS,
        Config.SEQ_LEN,
    )

    preds = model.predict(x)

    assert preds.shape == (Config.BATCH_SIZE,)
    assert torch.isfinite(preds).all()
    assert (preds >= 0).all()
    assert (preds <= Config.TARGET_CAP_SEC).all()

    print("[PASS] Forward test")
    print("Input shape:", x.shape)
    print("Output shape:", preds.shape)


def test_training():

    model = SingleWindowCNN()
    model.train()

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=Config.LEARNING_RATE,
    )

    criterion = nn.L1Loss()

    x = torch.randn(
        Config.BATCH_SIZE,
        Config.IN_CHANNELS,
        Config.SEQ_LEN,
    )

    y = torch.rand(Config.BATCH_SIZE) * 600

    before = model.head[-1].weight.detach().clone()

    optimizer.zero_grad()

    preds = model(x)
    loss = criterion(preds, y)

    loss.backward()

    grad = model.head[-1].weight.grad

    assert grad is not None
    assert torch.isfinite(grad).all()
    assert torch.isfinite(loss)

    optimizer.step()

    after = model.head[-1].weight.detach()

    assert not torch.equal(before, after)

    print("[PASS] Training and backpropagation test")
    print("Training loss:", round(loss.item(), 4))


def test_streaming():

    model = SingleWindowCNN()

    x = torch.randn(
        1,
        Config.IN_CHANNELS,
        Config.SEQ_LEN,
    )

    model.reset_state()

    preds = model.predict(x)

    assert preds.shape == (1,)
    assert torch.isfinite(preds).all()

    print("[PASS] Streaming test")


def test_stateless():

    model = SingleWindowCNN()

    x1 = torch.randn(1, 4, 640)
    x2 = torch.randn(1, 4, 640)

    pred_before = model.predict(x1)

    model.predict(x2)

    pred_after = model.predict(x1)

    assert torch.allclose(pred_before, pred_after)

    print("[PASS] Stateless prediction test")


def test_deepcopy():

    model = SingleWindowCNN()
    model_copy = copy.deepcopy(model)

    x = torch.randn(1, 4, 640)

    pred_original = model.predict(x)
    pred_copy = model_copy.predict(x)

    assert torch.allclose(pred_original, pred_copy)

    print("[PASS] Deepcopy test")


def main():

    torch.manual_seed(Config.SEED)

    print("=" * 50)
    print("T11 - SYNTHETIC DATA TESTS")
    print("=" * 50)

    test_forward()
    test_training()
    test_streaming()
    test_stateless()
    test_deepcopy()

    print("=" * 50)
    print("ALL T11 TESTS PASSED!")
    print("=" * 50)


if __name__ == "__main__":
    main()
