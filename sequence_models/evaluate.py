"""Accuracy and confusion matrices for the sequence models."""
import torch

from .data import MISSING_TOKEN


@torch.no_grad()
def evaluate_classifier(model, x, y):
    """Return (accuracy, confusion matrix); rows are true classes, columns predictions."""
    scores = model(x)
    predicted = scores.argmax(dim=1)
    n_classes = scores.shape[1]
    confusion = torch.zeros(n_classes, n_classes, dtype=torch.long)
    for true, pred in zip(y.cpu(), predicted.cpu()):
        confusion[true, pred] += 1
    return (predicted == y).float().mean().item(), confusion


def character_accuracy(predicted, plaintext, ciphertext):
    """Character accuracy overall, on intact positions and on corrupted positions."""
    correct = predicted == plaintext
    missing = ciphertext == MISSING_TOKEN

    def mean(values):
        return values.float().mean().item() if values.numel() else float("nan")

    return {"all": mean(correct), "intact": mean(correct[~missing]),
            "corrupted": mean(correct[missing])}
