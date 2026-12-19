"""Test accuracy for the digit classifiers."""
import torch


@torch.no_grad()
def accuracy(model, loader, device="cpu", batch_statistics=False):
    """Percentage of correctly classified images.

    The accuracies listed in the README were measured with the batch-norm layers still
    in training mode, so each test batch was normalised with its own statistics. Set
    ``batch_statistics=True`` to repeat that protocol. The default is the usual
    evaluation mode, which can give a different number.
    """
    was_training = model.training
    model.train(batch_statistics)
    correct = total = 0
    for images, labels in loader:
        predicted = model(images.to(device)).argmax(dim=1)
        correct += (predicted == labels.to(device)).sum().item()
        total += labels.size(0)
    model.train(was_training)
    return 100 * correct / total
