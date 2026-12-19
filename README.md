# Deep Learning in PyTorch: Sequences, Compact CNNs and Generative Models

Three PyTorch projects: LSTMs that read corrupted encrypted text, digit classifiers with very few parameters, and a VAE and a GAN that generate faces.

![Main results of the three projects](assets/overview.png)

## Overview

| Project | Question | Main result |
| --- | --- | --- |
| [Sequence models](sequence_models/) | Can an LSTM decode a Vigenère cipher when some characters are lost in transmission? | 90.59% of all characters correct; 25.04% of the lost ones |
| [Efficient CNNs](efficient_cnn/) | How small can an SVHN digit classifier be? | 93.06% test accuracy with 36,554 parameters, against 93.24% for a plain CNN with 1,129,610 |
| [Face generation](face_generation/) | How do a VAE and a GAN behave with the same backbone and the same 20 epochs? | VAE reconstruction MSE of 0.0058 per pixel, with more realistic samples than the GAN |

Each project has its own folder with models, data loading, training and evaluation code, plus a README with the full results and their limits. Each one also has a notebook that goes through the analysis.

Built in a team of three.

## Approach

**Sequence models.** An LSTM classifies short time series into six classes, and a stacked character-level LSTM turns ciphertext into plaintext. The training messages are complete but the test messages have 12.5% of their characters replaced by `-`. To close that gap, the model sees every message twice per epoch: once intact and once with a new random corruption.

**Efficient CNNs.** A plain CNN sets the reference. Two compact designs follow, under a budget of 150,000 parameters: SqueezeNet-style Fire modules and MobileNet-style depthwise separable convolutions. A separable network is then adapted to two unseen digits with 200 images.

**Face generation.** The VAE encoder and the GAN discriminator share one architecture, and so do the VAE decoder and the GAN generator. This keeps the comparison about the training objective, not about network size.

```mermaid
flowchart LR
    subgraph VAE
        X[face] --> E[encoder] --> Z["mean, variance"] --> D[decoder] --> R[reconstruction]
    end
    subgraph GAN
        N[noise] --> G["generator = decoder"] --> F[generated face] --> C["discriminator = encoder"]
    end
```

## Results

| Task | Model | Test result |
| --- | --- | --- |
| 6-class sequences | LSTM, 2 layers, 64 units | 95.56% (86 of 90) |
| Corrupted Vigenère | LSTM, 4 layers, 32 units | 90.59% of characters |
| SVHN, 10 digits | 5 separable blocks, 36,554 parameters | 93.06% |
| SVHN, 10 digits | 7 separable blocks, 81,178 parameters | 93.36% |
| SVHN, 10 digits | 12 separable blocks, 287,546 parameters (over the budget) | 93.96% |
| SVHN, digit 9 or 0 | Fine-tuned on 200 images | 94.02% |

What to keep in mind when reading these numbers:

- Every figure comes from a single training run. Hyper-parameters were compared on the test set, without a separate validation split, so the best scores are somewhat optimistic.
- The sequence classifier is unstable: the same configuration scored 68.89% in another run.
- The SVHN accuracies were measured with batch normalisation using the statistics of each test batch. See the [project README](efficient_cnn/README.md#evaluation-protocol).
- The VAE error was measured on the images it was trained on. No quantitative score, such as FID, was computed for the generated faces.

## Repository structure

```
sequence_models/    LSTM classifier, cipher decoder, corruption augmentation
efficient_cnn/      plain CNN, Fire modules, separable CNNs, staged fine-tuning
face_generation/    VAE, GAN, latent interpolation
notebooks/          one walkthrough per project
results/            recorded metrics behind every figure (JSON)
scripts/figures.py  draws the figures in assets/ from results/
tests/              shape, parameter-count and training-step checks
```

## Getting started

```bash
pip install -r requirements.txt
pytest                      # runs on random tensors, no data needed
python scripts/figures.py   # redraws the figures
jupyter lab notebooks/      # the notebooks run without data too
```

Training needs the datasets, which are not included:

| Data | Where it comes from | Expected file |
| --- | --- | --- |
| SVHN cropped digits | [Stanford](http://ufldl.stanford.edu/housenumbers/) | `data/svhn/train_32x32.mat`, `test_32x32.mat` |
| Cohn-Kanade faces | On request from the [dataset authors](https://www.jeffcohn.net/resources/) | `.mat` with key `X`, 64x64x1xN, uint8 |
| Time series and messages | Not public; the formats are described in the [project README](sequence_models/README.md#data) | `.npz` and `.pkl` |

```bash
python -m efficient_cnn.train --model separable --data data/svhn
python -m sequence_models.train decrypt --train data/training.pkl --test data/testing_corrupted.pkl
python -m face_generation.train vae --data data/faces.mat
```

## Tech stack

Python, PyTorch, torchvision, NumPy, SciPy, Matplotlib, pytest.

## Acknowledgements

Parts of the architecture code are adapted from supplied example notebooks: the recurrent networks and their training loop, the SVHN loader and training loop, and the VAE and GAN, which were first written for MNIST.

## References

- Howard et al., [MobileNets](https://arxiv.org/abs/1704.04861), 2017.
- Sandler et al., [MobileNetV2](https://arxiv.org/abs/1801.04381), 2018.
- Iandola et al., [SqueezeNet](https://arxiv.org/abs/1602.07360), 2016.
- Kingma and Welling, [Auto-Encoding Variational Bayes](https://arxiv.org/abs/1312.6114), 2013.
- Goodfellow et al., [Generative Adversarial Networks](https://arxiv.org/abs/1406.2661), 2014.
- Netzer et al., Reading Digits in Natural Images with Unsupervised Feature Learning, 2011.
- Kanade, Cohn and Tian, Comprehensive Database for Facial Expression Analysis, 2000.
