"""Export the trained MNIST model or a tiny offline example for C++."""

import argparse

import numpy as np
import torch
from torch import nn

from train_mnist import ROOT, load_split, make_model


@torch.inference_mode()
def export(prefix, model, inputs, labels):
    first, relu, last = model.eval()
    if not isinstance(relu, nn.ReLU):
        raise ValueError("mlp1 expects ReLU between dense layers")
    scores = model(inputs)
    if not all(torch.isfinite(t).all() for t in (inputs, scores, *model.parameters())):
        raise ValueError("Expected finite inputs, scores and parameters")

    prefix.parent.mkdir(parents=True, exist_ok=True)
    with prefix.with_suffix(".mlp1").open("w", encoding="ascii", newline="\n") as file:
        print("mlp1", 2, first.in_features, file=file)
        for layer in (first, last):
            # PyTorch and the C++ loader both store one row per output neuron.
            print(layer.out_features, file=file)
            np.savetxt(file, layer.weight.numpy(), fmt="%.9g")
            np.savetxt(file, layer.bias.numpy()[None, :], fmt="%.9g")

    with prefix.with_suffix(".ref").open("w", encoding="ascii", newline="\n") as file:
        print("ref1", len(inputs), first.in_features, last.out_features, file=file)
        rows = torch.cat((labels[:, None], inputs, scores), dim=1)
        np.savetxt(file, rows.numpy(), fmt="%.9g")
    correct = (scores.argmax(1) == labels).sum().item()
    print(f"{prefix.name}: PyTorch got {correct}/{len(labels)} labels correct")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fixture", action="store_true", help="Use a tiny network without a checkpoint or dataset")
    args = parser.parse_args()
    if args.fixture:
        model = nn.Sequential(nn.Linear(2, 3), nn.ReLU(), nn.Linear(3, 2))
        model.load_state_dict({
            "0.weight": torch.tensor([[1., -1.], [-1., 1.], [1., 1.]]),
            "0.bias": torch.tensor([0., 0., -0.5]),
            "2.weight": torch.tensor([[2., -1., 0.5], [-1., 2., 0.5]]),
            "2.bias": torch.tensor([-0.25, 0.25]),
        })
        inputs = torch.tensor([[1., 0.], [0., 1.], [0.5, 0.5]])
        export(ROOT / "tests" / "fixtures" / "tiny", model, inputs, torch.tensor([0, 1, 0]))
        return

    prefix = ROOT / "models" / "local" / "mnist"
    model = make_model()
    model.load_state_dict(torch.load(prefix.with_suffix(".pt"), map_location="cpu", weights_only=True))
    inputs, labels = load_split(train=False)
    export(prefix, model, inputs[:100], labels[:100])


if __name__ == "__main__":
    main()
