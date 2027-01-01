"""Train the Phase 2 CPU classifier and save a local checkpoint."""

import json
import platform
from pathlib import Path

import numpy as np
import torch
import torchvision
from torch import nn
from torchvision import datasets, transforms

ROOT = Path(__file__).resolve().parents[1]
SEED = 42
BATCH_SIZE = 128
EPOCHS = 5
LEARNING_RATE = 0.001


def load_split(train):
    dataset = datasets.MNIST(ROOT / "data", train=train, download=True)
    # Convert once for all epochs. Keep the image dimension separate.
    features = dataset.data.flatten(start_dim=1).float().div_(255)
    if train:
        images, labels = zip(*(dataset[i] for i in range(8)))
        batch = torch.stack([transforms.ToTensor()(image) for image in images])
        torch.testing.assert_close(batch.flatten(1), features[:8], rtol=0, atol=0)
        torch.testing.assert_close(torch.tensor(labels), dataset.targets[:8])
        print(f"Batch {list(batch.shape)} -> {list(features[:8].shape)}, labels {labels}")
        row, col = 5, 23
        index = row * 28 + col
        print(f"Image 0 pixel ({row}, {col}) = {dataset.data[0, row, col]} -> "
              f"feature {index} = {features[0, index]:.6f}")
    return features, dataset.targets


def make_model():
    return nn.Sequential(nn.Linear(784, 128), nn.ReLU(), nn.Linear(128, 10))


def main():
    torch.manual_seed(SEED)
    torch.set_num_threads(2)
    train_x, train_y = load_split(train=True)
    test_x, test_y = load_split(train=False)
    model = make_model()
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)
    loss_fn = nn.CrossEntropyLoss()

    for epoch in range(EPOCHS):
        total_loss = 0.0
        for indices in torch.randperm(len(train_y)).split(BATCH_SIZE):
            optimizer.zero_grad()
            logits = model(train_x[indices])
            loss = loss_fn(logits, train_y[indices])
            loss.backward()
            optimizer.step()
            total_loss += loss.item() * len(indices)
        print(f"Epoch {epoch + 1}: mean training loss {total_loss / len(train_y):.4f}")

    model.eval()
    with torch.inference_mode():
        logits = model(test_x)
        if not torch.isfinite(logits).all():
            raise RuntimeError("Non-finite test logits")
        correct = (logits.argmax(dim=1) == test_y).sum().item()
    metadata = {
        "model": "784 -> 128 -> ReLU -> 10 linear logits",
        "preprocessing": "MNIST uint8, row-major flatten, FP32 / 255 once",
        "seed": SEED, "epochs": EPOCHS, "batch_size": BATCH_SIZE,
        "optimizer": "Adam", "learning_rate": LEARNING_RATE,
        "cpu_threads": torch.get_num_threads(), "python": platform.python_version(),
        "torch": torch.__version__, "torchvision": torchvision.__version__, "numpy": np.__version__,
        "test_correct": correct, "test_size": len(test_y), "test_accuracy": correct / len(test_y),
    }
    output = ROOT / "models" / "local"
    output.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), output / "mnist.pt")
    (output / "mnist.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    print(f"Test accuracy: {correct}/{len(test_y)} ({correct / len(test_y):.2%})")


if __name__ == "__main__":
    main()
