# Sequence models

LSTMs for two problems: classifying short time series, and decoding encrypted messages that arrive with missing characters.

## 1. Corrupted Vigenère messages

**Problem.** Each message has 32 letters encrypted with a 7-letter key. The 8,000 training messages are complete. In the 2,000 test messages, 4 of the 32 characters are replaced by `-`:

```
received   BYK-JJV-CWHFOAWCPC-NKUPHAKJLEYL-
truth      MARYSHOWEDTOMTHEWORLDFROMTHEPAST
predicted  MARYSHOUEDTOMTHEWORLDFROMTHEPAST
```

Subtracting plaintext from ciphertext gives the key, `PYTORCH`, and encrypting every training message with it confirms the result. The key decodes the intact characters, but it says nothing about the missing ones. Those have to be guessed from context.

**Model.** Letter embedding (8) → 4 LSTM layers (32 units) → softmax over 27 symbols at each position.

**Robustness.** Every epoch trains on the intact messages plus a copy with 4 random characters masked. The mask is drawn again each time. Training uses full batches, Adam at 1e-2 and a learning rate divided by 10 every 1,000 epochs.

**Results**

| Characters | Accuracy |
| --- | --- |
| Intact (87.5% of the text) | 99.95% |
| Corrupted (12.5%) | 25.04% |
| All | 90.59% |

![Training curves](../assets/decrypter_training.png)

The split matters. The network learns the cipher almost perfectly, and the remaining error is nearly all in the missing letters. There it gets 1 in 4 right, against about 1 in 26 for a uniform guess. The split was computed from the saved weights, which reproduce the overall score recorded during training.

Size stopped helping early. All the 32-unit models reached the same level:

| Hidden size | Layers | Embedding | Epochs | Accuracy |
| --- | --- | --- | --- | --- |
| 5 | 2 | 2 | 5000 | 33.3% |
| 16 | 3 | 4 | 4000 | 89.2% |
| 32 | 3 | 2 | 5000 | 90.5% |
| 32 | 2 | 32 | 4000 | 90.5% |
| 32 | 4 | 8 | 3000 | 90.6% |

**Limit.** The LSTM reads left to right, so it cannot use the letters after a gap. A bidirectional model is the natural next step; it was not tested.

## 2. Six-class time series

**Problem.** 210 training and 90 test series of 40 values, in six classes.

**Model.** LSTM → last hidden state → linear layer → activation → cross-entropy. Trained with Adam at 1e-3 for 6,000 full-batch epochs.

**Results**

| Hidden size | Layers | Final training loss | Test accuracy |
| --- | --- | --- | --- |
| 64 | 2 | 0.017 | 95.56% |
| 64 | 1 | 0.565 | 91.11% |
| 16 | 3 | 0.588 | 85.56% |

![Confusion matrix of the 2-layer, 64-unit LSTM](../assets/sequence_confusion.png)

All four errors of the first model are series of class 1.

With one layer, the LSTM beat the plain RNN in 19 of the 20 combinations of hidden size and activation that were compared.

**Two lessons about the output activation.** It sits between the linear layer and the cross-entropy, and it explains most of the odd results:

- With ReLU, some runs end at a loss of 1.7918 and 15.56% accuracy. That loss is ln 6, the value for six equal scores: every output was cut to zero and no gradient was left.
- With Tanh the scores stay in [-1, 1], so the loss cannot go below ln(1 + 5e⁻²) ≈ 0.517. This is why two accurate models in the table show a high loss.

Passing the raw scores to the loss would avoid both problems.

**Stability.** Results vary a lot between runs. The 2-layer, 64-unit model scored 95.56% in one run and 68.89% in another. With 90 test series, one series is worth 1.1 points.

## Data

The datasets are not public and are not included. To use your own:

- Time series: an `.npz` file with `X_train`, `Y_train`, `X_test` and `Y_test`; series of shape (N, 40), labels from 0 to 5.
- Messages: a pickled list of `(ciphertext, plaintext)` pairs of integer tensors, with A-Z as 0-25 and `-` as 26. `vigenere_encrypt` and `corrupt_messages` in `data.py` can build such pairs from any text.

## Run

```bash
python -m sequence_models.train classify --data data/series.npz --activation relu
python -m sequence_models.train decrypt --train data/training.pkl --test data/testing_corrupted.pkl
```
