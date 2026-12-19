# Efficient CNNs for street-view digits

How far can a digit classifier shrink before accuracy drops? The data is [SVHN](http://ufldl.stanford.edu/housenumbers/): 32x32 colour crops of house numbers, with 26,032 test images. The target was the best accuracy with at most 150,000 parameters.

## Models

- **Plain CNN.** Six 3x3 convolutions (32 to 256 channels) with global average pooling. It is the reference, with no size limit.
- **Fire modules.** Based on SqueezeNet: a 1x1 "squeeze" layer followed by two "expand" branches.
- **Separable networks.** Based on MobileNet: each convolution is split into a 3x3 filter per channel and a 1x1 mix across channels. Three depths were trained: 5, 7 and 12 blocks.

## Results

![Parameters against test accuracy](../assets/size_accuracy.png)

| Model | Parameters | Within budget | Test accuracy |
| --- | --- | --- | --- |
| Plain CNN | 1,129,610 | reference | 93.24% |
| Fire modules, 1x1 only | 156,948 | no | 56.50% |
| Separable, 5 blocks | 36,554 | yes | 93.06% |
| Separable, 7 blocks, width 0.75 | 81,178 | yes | 93.36% |
| Separable, 12 blocks | 287,546 | no | 93.96% |

- **Separable convolutions carry the result.** The 5-block network has 31 times fewer parameters than the plain CNN and loses 0.18 points.
- **Extra size buys little.** Going from 36,554 to 287,546 parameters adds 0.9 points. A second run of the 7-block network scored 92.72% instead of 93.36%, so part of that gain is within run-to-run variation.
- **The Fire network failed for a concrete reason.** Both expand branches use 1x1 filters, while SqueezeNet makes one of them 3x3. After the first layer, no convolution looks at neighbouring pixels, so the network can hardly see shapes. `FireModule` accepts `expand_kernels=(1, 3)` for the original layout, which was not trained.

## Transfer to two unseen digits

A 9-block separable network was trained on digits 1 to 8 and then adapted to digits 9 and 0 with 200 images, 100 of each. Blocks were updated one after another, starting from the last, for 10 epochs each. The test set has 9,407 images.

![Accuracy after each fine-tuning stage](../assets/transfer.png)

| Blocks updated | Test accuracy |
| --- | --- |
| None | 6.61% |
| 9 | 92.74% |
| 9, 8 | 93.10% |
| 9, 8, 7 | 92.31% |
| 9, 8, 7, 6 | 92.17% |
| 9, 8, 7, 6, 5 | 94.02% |

Updating only the last block already recovers most of the accuracy. The later stages move it by about a point in both directions, which is too little to rank them from single runs.

This is a two-class test. The network keeps its eight outputs and reuses two of them for the new digits, so it can no longer name the digits it was first trained on. The classifier head keeps its pre-trained weights throughout.

## Evaluation protocol

The accuracies above were measured with batch normalisation in training mode: each test batch of 256 images (64 in the transfer test) was normalised with its own mean and variance. A prediction therefore depends slightly on the other images in its batch. `accuracy(..., batch_statistics=True)` repeats this protocol. The default uses the stored statistics, the standard choice, and may give different numbers.

Models were compared on the test set, without a validation split.

## Run

```bash
python -m efficient_cnn.train --model baseline  --data data/svhn
python -m efficient_cnn.train --model separable --data data/svhn --width 1.0
```

The folder must contain `train_32x32.mat` and `test_32x32.mat`. Use `fine_tune_in_stages` in `train.py` for the transfer experiment.
