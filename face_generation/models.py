"""Convolutional encoder/decoder shared by the VAE and the GAN (64x64, one channel)."""
import torch
from torch import nn


class EncoderBlock(nn.Module):
    """Optional 2x average pooling, then convolution, batch norm and ReLU."""

    def __init__(self, c_in, c_out, downsample=False):
        super().__init__()
        self.pool = nn.AvgPool2d(2) if downsample else nn.Identity()
        self.conv = nn.Conv2d(c_in, c_out, 3, padding=1)
        self.bn = nn.BatchNorm2d(c_out)

    def forward(self, x):
        return torch.relu(self.bn(self.conv(self.pool(x))))


class DecoderBlock(nn.Module):
    """Batch norm and ReLU, 2x nearest-neighbour upsampling, then convolution."""

    def __init__(self, c_in, c_out):
        super().__init__()
        self.bn = nn.BatchNorm2d(c_in)
        self.up = nn.Upsample(scale_factor=2, mode="nearest")
        self.conv = nn.Conv2d(c_in, c_out, 3, padding=1)

    def forward(self, x):
        return self.conv(self.up(torch.relu(self.bn(x))))


class Encoder(nn.Module):
    """64x64 image -> 16x16 feature map -> vector of ``out_features``."""

    def __init__(self, out_features, base_channels=16):
        super().__init__()
        c = base_channels
        self.layers = nn.Sequential(EncoderBlock(1, c), EncoderBlock(c, 2 * c, downsample=True),
                                    EncoderBlock(2 * c, 4 * c, downsample=True))
        self.fc = nn.Linear(16 * 16 * 4 * c, out_features)

    def forward(self, x):
        return self.fc(self.layers(x).flatten(1))


class Decoder(nn.Module):
    """Latent vector -> 8x8 feature map -> 64x64 image with values in [0, 1]."""

    def __init__(self, latent_dim, base_channels=16):
        super().__init__()
        c = base_channels
        self.channels = 4 * c
        self.fc = nn.Linear(latent_dim, 8 * 8 * 4 * c)
        self.layers = nn.Sequential(DecoderBlock(4 * c, 2 * c), DecoderBlock(2 * c, c),
                                    DecoderBlock(c, 1))

    def forward(self, z):
        return torch.sigmoid(self.layers(self.fc(z).view(-1, self.channels, 8, 8)))


class VAE(nn.Module):
    """Gaussian-latent variational autoencoder."""

    def __init__(self, latent_dim=64, base_channels=16):
        super().__init__()
        self.latent_dim = latent_dim
        self.encoder = Encoder(2 * latent_dim, base_channels)
        self.decoder = Decoder(latent_dim, base_channels)

    def encode(self, x):
        """Return the mean and log-variance of q(z|x)."""
        return self.encoder(x).chunk(2, dim=1)

    @staticmethod
    def sample_latent(mean, log_var):
        """Reparameterisation trick: z = mean + std * noise."""
        return mean + torch.exp(0.5 * log_var) * torch.randn_like(mean)

    def forward(self, x):
        mean, log_var = self.encode(x)
        return self.decoder(self.sample_latent(mean, log_var)), mean, log_var


class Discriminator(nn.Module):
    """The VAE encoder with a single output: probability that an image is real."""

    def __init__(self, base_channels=16):
        super().__init__()
        self.classifier = Encoder(1, base_channels)

    def forward(self, x):
        return torch.sigmoid(self.classifier(x))


class Generator(nn.Module):
    """The VAE decoder fed with standard normal noise."""

    def __init__(self, latent_dim=64, base_channels=16):
        super().__init__()
        self.latent_dim = latent_dim
        self.decoder = Decoder(latent_dim, base_channels)

    def forward(self, z):
        return self.decoder(z)

    def sample(self, n_samples, device="cpu"):
        """Generate ``n_samples`` images from random noise."""
        return self(torch.randn(n_samples, self.latent_dim, device=device))
