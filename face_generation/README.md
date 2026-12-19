# Face generation with a VAE and a GAN

Two generative models trained on 64x64 grey-scale crops from the Cohn-Kanade facial expression database. Both use the same building blocks and the same 64-dimensional latent space, so the difference lies in how they learn.

**No faces are shown here.** The dataset contains identifiable people and its licence restricts publication. Reconstructions and samples can resemble the people in it, so they are left out too.

## Models

| | VAE | GAN |
| --- | --- | --- |
| Encoder blocks | encoder: image → mean and variance | discriminator: image → real or fake |
| Decoder blocks | decoder: latent → image | generator: noise → image |
| Objective | pixel MSE + 0.0001 × KL divergence | non-saturating adversarial loss |
| Training | Adam at 1e-3, batches of 256, 20 epochs | Adam at 5e-4, batches of 64, 20 epochs |

The encoder has three convolutional blocks with average pooling. The decoder mirrors it with nearest-neighbour upsampling. The GAN alternates: one batch updates the generator, the next one the discriminator.

## Results

![VAE training curves](../assets/vae_training.png)

**VAE.** Training MSE falls from 0.0155 in epoch 1 to 0.0072 in epoch 20, and the KL term settles near 32.5. Decoding the latent mean instead of a random sample gives an MSE of 0.0058 over the whole dataset after epoch 19. This error does not fall steadily: it went up to 0.0072 after epoch 17.

![GAN training curves](../assets/gan_training.png)

**GAN.** The log covers the first 11 of 20 epochs. The generator loss goes from 4.55 to 4.20 after a peak of 5.44, and the discriminator loss stays between 0.07 and 0.16. Such a low value means that the discriminator tells real from generated images easily: the two networks were not balanced at that point.

**Comparison, by eye.** With the same 20 epochs, the VAE produced the more realistic faces. Its samples are smooth and somewhat blurred, as expected from a pixel-wise loss.

**The weight of the KL term** decides what the VAE is good at. A low weight favours reconstruction, but a weakly regularised latent space gives noisier images when sampling from random noise.

## Limits

- The reconstruction error is measured on the training images. There was no held-out set, so it does not show how well the model handles new people.
- The comparison is visual. No FID or similar score was computed.

## Run

```bash
python -m face_generation.train vae --data data/faces.mat
python -m face_generation.train gan --data data/faces.mat
```

`data/faces.mat` must hold a uint8 array `X` of shape (64, 64, 1, N). Access to the database is granted by its [authors](https://www.jeffcohn.net/resources/). `interpolate` in `evaluate.py` decodes the path between two latent vectors.
