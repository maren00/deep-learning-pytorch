"""Loading, Vigenere helpers and the corruption augmentation."""
import pickle

import numpy as np
import torch

VOCABULARY = "ABCDEFGHIJKLMNOPQRSTUVWXYZ-"
MISSING_TOKEN = VOCABULARY.index("-")


def load_sequence_dataset(path):
    """Read the 6-class series from an .npz file as (x_train, y_train, x_test, y_test)."""
    data = np.load(path)

    def series(key):
        return torch.from_numpy(data[key]).float().unsqueeze(2)

    def labels(key):
        return torch.from_numpy(data[key].reshape(-1).astype(int)).long()

    return series("X_train"), labels("Y_train"), series("X_test"), labels("Y_test")


def load_message_pairs(path):
    """Read a pickled list of (ciphertext, plaintext) index tensors.

    Unpickling runs code from the file, so only open files you trust.
    """
    with open(path, "rb") as handle:
        pairs = pickle.load(handle)
    return torch.stack([p[0] for p in pairs]), torch.stack([p[1] for p in pairs])


def tokens_to_text(tokens):
    """Turn a sequence of vocabulary indices into a string."""
    return "".join(VOCABULARY[int(t)] for t in tokens)


def text_to_tokens(text):
    """Turn a string of A-Z and '-' into a tensor of vocabulary indices."""
    return torch.tensor([VOCABULARY.index(c) for c in text])


def vigenere_encrypt(plaintext, key):
    """Shift every letter of ``plaintext`` by the matching letter of the repeated key."""
    shifts = [ord(k) - ord("A") for k in key]
    return "".join(
        chr((ord(c) - ord("A") + shifts[i % len(shifts)]) % 26 + ord("A"))
        for i, c in enumerate(plaintext)
    )


def recover_keystream(ciphertext, plaintext):
    """Subtract plaintext from ciphertext, letter by letter, to expose the key."""
    return "".join(
        chr((ord(c) - ord(p)) % 26 + ord("A")) for c, p in zip(ciphertext, plaintext)
    )


def corrupt_messages(tokens, missing_prob=0.125):
    """Replace a random subset of each message with '-'.

    Exactly ``int(length * missing_prob)`` positions are masked per message
    (4 of 32 at the default rate). Calling this once per epoch gives the model a
    different corruption pattern every time.
    """
    corrupted = tokens.clone()
    length = tokens.size(1)
    n_missing = int(length * missing_prob)
    for row in range(len(tokens)):
        corrupted[row, torch.randperm(length)[:n_missing]] = MISSING_TOKEN
    return corrupted
