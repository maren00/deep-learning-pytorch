"""Recurrent networks used in the two sequence experiments."""
import torch
from torch import nn


class SequenceClassifier(nn.Module):
    """RNN/LSTM encoder with a linear classifier on the last hidden state.

    ``activation`` is applied to the class scores before the cross-entropy loss.
    It was one of the hyper-parameters compared (ReLU, Tanh, Sigmoid, Softmax).
    It also limits how far the loss can fall: see the project README.
    """

    def __init__(self, input_size=1, hidden_size=64, num_layers=2, use_lstm=True,
                 n_classes=6, activation=None):
        super().__init__()
        rnn = nn.LSTM if use_lstm else nn.RNN
        self.use_lstm = use_lstm
        self.rnn = rnn(input_size, hidden_size, num_layers=num_layers, batch_first=True)
        self.activation = activation if activation is not None else nn.Tanh()
        self.last_linear = nn.Linear(hidden_size, n_classes)

    def forward(self, x):
        """Map (batch, length, input_size) to (batch, n_classes) scores."""
        _, state = self.rnn(x)
        hidden = state[0] if self.use_lstm else state
        return self.activation(self.last_linear(hidden[-1]))


class DecrypterNetwork(nn.Module):
    """Character-level decoder: embedding -> stacked RNN/LSTM -> letter distribution.

    The recurrence runs left to right only, so the prediction at position ``t``
    cannot use the characters that come after it.
    """

    def __init__(self, num_letters=27, embedding_size=8, hidden_size=32,
                 num_layers=4, use_lstm=True):
        super().__init__()
        rnn = nn.LSTM if use_lstm else nn.RNN
        self.letters_embedder = nn.Embedding(num_letters, embedding_size)
        self.rnn = rnn(embedding_size, hidden_size, num_layers=num_layers, batch_first=True)
        self.last_linear = nn.Linear(hidden_size, num_letters)

    def forward(self, tokens):
        """Map (batch, length) token ids to (batch, length, num_letters) probabilities."""
        hidden, _ = self.rnn(self.letters_embedder(tokens))
        return torch.softmax(self.last_linear(hidden), dim=-1)
