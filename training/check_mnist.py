"""Inspect the MNIST input pipeline and run an untrained CPU classifier."""

import argparse
from pathlib import Path

import numpy as np
import torch
import torchvision
from torch import nn
from torchvision import datasets, transforms


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mnist", action="store_true", help="Download MNIST if needed and inspect training image 0")
    args = parser.parse_args()

    print(f"torch {torch.__version__}, torchvision {torchvision.__version__}, numpy {np.__version__}")
    if torch.version.cuda is not None:
        raise RuntimeError("Expected a CPU-only PyTorch build")

    if args.mnist:
        root = Path(__file__).resolve().parents[1] / "data"
        dataset = datasets.MNIST(root, train=True, download=True)
        image, label = dataset[0]
        pixels = np.array(image)
        print(f"Training image 0, label {label}")
        for row in pixels:
            print("".join(" .:+#"[int(p) * 4 // 255] for p in row))
    else:
        pixels = np.zeros((28, 28), dtype=np.uint8)
        pixels[0, :3] = [0, 128, 255]
        print("Synthetic image for offline testing")

    # Add a channel, scale bytes to FP32 [0, 1], then add a batch dimension.
    batch = transforms.ToTensor()(pixels).unsqueeze(0)
    features = batch.flatten(start_dim=1)
    expected = torch.from_numpy(pixels.reshape(1, 784)).float() / 255
    torch.testing.assert_close(features, expected)
    print(f"Batch {list(batch.shape)} -> features {list(features.shape)}")
    row, col = np.unravel_index(np.argmax(pixels), pixels.shape)
    index = row * 28 + col
    print(f"Pixel ({row}, {col}) = {pixels[row, col]} -> feature {index} = {features[0, index].item():.6f}")

    torch.manual_seed(42)
    model = nn.Sequential(nn.Linear(784, 128), nn.ReLU(), nn.Linear(128, 10)).cpu().eval()
    with torch.inference_mode():
        scores = model(features)
    if scores.device.type != "cpu" or scores.shape != (1, 10) or not torch.isfinite(scores).all():
        raise RuntimeError("Expected ten finite scores on CPU")
    print("CPU forward pass passed. The ten scores come from untrained weights.")


if __name__ == "__main__":
    main()
