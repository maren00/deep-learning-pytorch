"""Reconstruction error and latent interpolation."""
import torch
from torch import nn


@torch.no_grad()
def reconstruction_error(vae, loader, device="cpu"):
    """Mean squared error per pixel, decoding the latent mean instead of a sample."""
    was_training = vae.training
    vae.eval()
    total = 0.0
    for images in loader:
        images = images.to(device)
        mean, _ = vae.encode(images)
        total += nn.functional.mse_loss(vae.decoder(mean), images).item()
    vae.train(was_training)
    return total / len(loader)


@torch.no_grad()
def interpolate(decoder, z_start, z_end, steps=12):
    """Decode ``steps`` evenly spaced points on the line from ``z_start`` to ``z_end``."""
    weights = torch.linspace(0, 1, steps, device=z_start.device)
    return torch.stack([decoder(z_start * (1 - w) + z_end * w) for w in weights])
