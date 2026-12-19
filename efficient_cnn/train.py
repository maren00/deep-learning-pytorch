"""SGD training, staged fine-tuning and a small command line interface."""
import argparse

import torch
from torch import nn
from torch.utils.data import DataLoader

from .data import SVHN, make_transforms
from .evaluate import accuracy
from .models import BaselineCNN, FireNet, SeparableNet, count_parameters


def train(model, loader, optimizer, epochs=10, device="cpu"):
    """Train with cross-entropy and return the mean loss of every epoch."""
    model.to(device).train()
    criterion = nn.CrossEntropyLoss()
    history = []
    for epoch in range(epochs):
        total = 0.0
        for images, labels in loader:
            loss = criterion(model(images.to(device)), labels.long().to(device))
            model.zero_grad()
            loss.backward()
            optimizer.step()
            total += loss.item()
        history.append(total / len(loader))
        print(f"epoch {epoch + 1}/{epochs}: loss {history[-1]:.4f}")
    return history


def fine_tune_in_stages(model, loader, n_blocks=5, epochs=10, lr=0.1, device="cpu"):
    """Adapt a pre-trained ``SeparableNet`` one block at a time, last block first.

    Each stage updates a single separable block for ``epochs`` epochs while the others,
    and the classifier head, keep their values.
    """
    model.to(device)
    history = []
    for block in list(model.blocks)[::-1][:n_blocks]:
        optimizer = torch.optim.SGD(block.parameters(), lr=lr, momentum=0.9, weight_decay=1e-5)
        history += train(model, loader, optimizer, epochs, device)
    return history


# Network, SGD settings, epochs and rotation range of the recorded runs.
RECIPES = {
    "baseline": (BaselineCNN, dict(lr=1e-3, momentum=0.95, weight_decay=1e-3), 15, 0),
    "fire": (FireNet, dict(lr=0.1, momentum=0.9, weight_decay=1e-5), 10, 15),
    "separable": (SeparableNet, dict(lr=0.1, momentum=0.9, weight_decay=1e-5), 10, 15),
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=RECIPES, default="separable")
    parser.add_argument("--width", type=float, default=1.0, help="width of the separable network")
    parser.add_argument("--data", default="data/svhn", help="folder with the two .mat files")
    parser.add_argument("--output", default=None, help="where to save the weights")
    args = parser.parse_args()

    build, sgd, epochs, rotation = RECIPES[args.model]
    model = build(width=args.width) if args.model == "separable" else build()
    print(f"{args.model}: {count_parameters(model):,} parameters")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    train_tf, test_tf = make_transforms(rotation=rotation)
    train_loader = DataLoader(SVHN(f"{args.data}/train_32x32.mat", train_tf), 256, shuffle=True)
    test_loader = DataLoader(SVHN(f"{args.data}/test_32x32.mat", test_tf), 256)
    model.to(device)
    train(model, train_loader, torch.optim.SGD(model.parameters(), **sgd), epochs, device)
    print(f"test accuracy {accuracy(model, test_loader, device):.2f}%")
    if args.output:
        torch.save(model.state_dict(), args.output)


if __name__ == "__main__":
    main()
