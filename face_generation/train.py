"""Training loops for the VAE and the GAN, and a small command line interface."""
import argparse

import torch
from torch import nn
from torch.utils.data import DataLoader

from .data import FaceImages
from .evaluate import reconstruction_error
from .models import VAE, Discriminator, Generator


def kl_divergence(mean, log_var):
    """KL(N(mean, var) || N(0, I)), summed over latent dimensions, averaged over the batch."""
    return 0.5 * (log_var.exp() + mean ** 2 - 1.0 - log_var).sum(dim=1).mean()


def train_vae(vae, loader, epochs=20, lr=1e-3, kl_weight=1e-4, device="cpu"):
    """Minimise per-pixel MSE + ``kl_weight`` * KL. Returns (mse, kl) for every epoch."""
    vae.to(device).train()
    optimizer = torch.optim.Adam(vae.parameters(), lr=lr, weight_decay=1e-5)
    history = []
    for epoch in range(epochs):
        mse_sum = kl_sum = 0.0
        for images in loader:
            images = images.to(device)
            reconstruction, mean, log_var = vae(images)
            mse = nn.functional.mse_loss(reconstruction, images)
            kl = kl_divergence(mean, log_var)
            optimizer.zero_grad()
            (mse + kl_weight * kl).backward()
            optimizer.step()
            mse_sum += mse.item()
            kl_sum += kl.item()
        history.append((mse_sum / len(loader), kl_sum / len(loader)))
        print(f"epoch {epoch + 1}/{epochs}: mse {history[-1][0]:.4f}, kl {history[-1][1]:.2f}")
    return history


def train_gan(generator, discriminator, loader, epochs=20, lr=5e-4, device="cpu"):
    """Alternate generator and discriminator updates, one network per batch.

    The generator minimises the non-saturating loss -log D(G(z)). Returns the mean
    (generator, discriminator) loss of every epoch.
    """
    generator.to(device).train()
    discriminator.to(device).train()
    opt_g = torch.optim.Adam(generator.parameters(), lr=lr, weight_decay=1e-5)
    opt_d = torch.optim.Adam(discriminator.parameters(), lr=lr, weight_decay=1e-5)
    history = []
    for epoch in range(epochs):
        g_sum = d_sum = 0.0
        for step, images in enumerate(loader):
            images = images.to(device)
            p_real = discriminator(images)
            p_fake = discriminator(generator.sample(len(images), device))
            g_loss = -torch.log(p_fake).mean()
            d_loss = -0.5 * (torch.log(p_real) + torch.log(1 - p_fake)).mean()
            loss, optimizer = (g_loss, opt_g) if step % 2 == 0 else (d_loss, opt_d)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            g_sum += g_loss.item()
            d_sum += d_loss.item()
        history.append((g_sum / len(loader), d_sum / len(loader)))
        print(f"epoch {epoch + 1}/{epochs}: G {history[-1][0]:.4f}, D {history[-1][1]:.4f}")
    return history


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", choices=("vae", "gan"))
    parser.add_argument("--data", required=True, help=".mat file with 64x64 face crops")
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--output", default=None, help="where to save the weights")
    args = parser.parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    batch_size = 256 if args.model == "vae" else 64
    loader = DataLoader(FaceImages(args.data), batch_size, shuffle=True)
    if args.model == "vae":
        model = VAE()
        train_vae(model, loader, args.epochs, device=device)
        print(f"reconstruction MSE {reconstruction_error(model, loader, device):.6f}")
    else:
        model = Generator()
        train_gan(model, Discriminator(), loader, args.epochs, device=device)
    if args.output:
        torch.save(model.state_dict(), args.output)


if __name__ == "__main__":
    main()
