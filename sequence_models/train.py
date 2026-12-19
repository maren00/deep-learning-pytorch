"""Full-batch training loops and a small command line interface."""
import argparse

import torch
from torch import nn

from .data import corrupt_messages, load_message_pairs, load_sequence_dataset
from .evaluate import character_accuracy, evaluate_classifier
from .models import DecrypterNetwork, SequenceClassifier

ACTIVATIONS = {"relu": nn.ReLU, "tanh": nn.Tanh, "sigmoid": nn.Sigmoid,
               "softmax": lambda: nn.Softmax(dim=1)}


def train_classifier(model, x, y, epochs=6000, lr=1e-3):
    """Full-batch Adam on cross-entropy. Returns the loss at every step."""
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    criterion = nn.CrossEntropyLoss()
    history = []
    for _ in range(epochs):
        optimizer.zero_grad()
        loss = criterion(model(x), y)
        loss.backward()
        optimizer.step()
        history.append(loss.item())
    return history


def train_decrypter(model, cipher, plain, test_cipher, test_plain, epochs=3000,
                    lr=1e-2, missing_prob=0.125, log_every=1000):
    """Train on intact messages plus a freshly corrupted copy of them at every epoch.

    The learning rate drops by 10x every 1000 epochs. Test metrics are recorded for
    plotting only: they do not influence the optimisation.
    """
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=1000, gamma=0.1)
    criterion = nn.CrossEntropyLoss()
    target = torch.cat([plain, plain])
    history = {"train_loss": [], "test_loss": [], "test_accuracy": []}

    def loss_fn(probs, labels):
        return criterion(probs.log().permute(0, 2, 1), labels)

    for epoch in range(epochs):
        optimizer.zero_grad()
        loss = loss_fn(model(torch.cat([cipher, corrupt_messages(cipher, missing_prob)])), target)
        loss.backward()
        optimizer.step()
        scheduler.step()

        with torch.no_grad():
            probs = model(test_cipher)
            accuracy = (probs.argmax(dim=2) == test_plain).float().mean().item()
            history["test_loss"].append(loss_fn(probs, test_plain).item())
        history["train_loss"].append(loss.item())
        history["test_accuracy"].append(accuracy)
        if epoch % log_every == 0:
            print(f"epoch {epoch}: train loss {loss.item():.3f}, test accuracy {accuracy:.3f}")
    return history


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="task", required=True)
    cls = sub.add_parser("classify", help="6-class sequence classification")
    cls.add_argument("--data", required=True, help=".npz file with X_train, Y_train, X_test, Y_test")
    cls.add_argument("--hidden-size", type=int, default=64)
    cls.add_argument("--num-layers", type=int, default=2)
    cls.add_argument("--activation", choices=ACTIVATIONS, default="relu")
    cls.add_argument("--rnn", action="store_true", help="plain RNN instead of LSTM")
    cls.add_argument("--epochs", type=int, default=6000)
    dec = sub.add_parser("decrypt", help="corrupted Vigenere decoding")
    dec.add_argument("--train", required=True)
    dec.add_argument("--test", required=True)
    dec.add_argument("--epochs", type=int, default=3000)
    args = parser.parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"

    if args.task == "classify":
        x, y, x_test, y_test = (t.to(device) for t in load_sequence_dataset(args.data))
        model = SequenceClassifier(hidden_size=args.hidden_size, num_layers=args.num_layers,
                                   use_lstm=not args.rnn,
                                   activation=ACTIVATIONS[args.activation]()).to(device)
        train_classifier(model, x, y, epochs=args.epochs)
        accuracy, confusion = evaluate_classifier(model, x_test, y_test)
        print(f"test accuracy {accuracy:.4f}\n{confusion}")
    else:
        cipher, plain = (t.to(device) for t in load_message_pairs(args.train))
        test_cipher, test_plain = (t.to(device) for t in load_message_pairs(args.test))
        model = DecrypterNetwork().to(device)
        train_decrypter(model, cipher, plain, test_cipher, test_plain, epochs=args.epochs)
        with torch.no_grad():
            predicted = model(test_cipher).argmax(dim=2)
        print(character_accuracy(predicted, test_plain, test_cipher))


if __name__ == "__main__":
    main()
