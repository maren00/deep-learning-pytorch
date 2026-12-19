"""Three digit classifiers: a plain CNN, a Fire-module network and a separable network."""
import torch
from torch import nn


def count_parameters(model):
    """Number of scalar parameters in a module."""
    return sum(p.numel() for p in model.parameters())


class BaselineCNN(nn.Module):
    """Six 3x3 convolutions in three stages, then global average pooling."""

    def __init__(self, num_classes=10):
        super().__init__()

        def conv(c_in, c_out, norm=True):
            layers = [nn.Conv2d(c_in, c_out, 3, padding=1)]
            if norm:
                layers.append(nn.BatchNorm2d(c_out))
            return layers + [nn.ReLU()]

        self.features = nn.Sequential(
            *conv(3, 32), *conv(32, 64), nn.MaxPool2d(2),
            *conv(64, 128), *conv(128, 128, norm=False), nn.MaxPool2d(2),
            *conv(128, 256), *conv(256, 256, norm=False), nn.MaxPool2d(2),
        )
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Linear(256, num_classes)

    def forward(self, x):
        return self.fc(torch.flatten(self.pool(self.features(x)), 1))


class FireModule(nn.Module):
    """SqueezeNet-style squeeze/expand block, as it was trained here.

    In SqueezeNet one of the two expand branches is 3x3. In the trained version both
    are 1x1 (``expand_kernels=(1, 1)``), so the block mixes channels but never looks at
    neighbouring pixels. Both branches share one batch-norm layer. Pass
    ``expand_kernels=(1, 3)`` for the branch layout of the paper, which was not trained.
    """

    def __init__(self, c_in, c_squeeze, c_expand, expand_kernels=(1, 1)):
        super().__init__()
        self.squeeze = nn.Conv2d(c_in, c_squeeze, 1, bias=False)
        self.squeeze_bn = nn.BatchNorm2d(c_squeeze)
        k_a, k_b = expand_kernels
        self.expand_a = nn.Conv2d(c_squeeze, c_expand, k_a, padding=k_a // 2, bias=False)
        self.expand_b = nn.Conv2d(c_squeeze, c_expand, k_b, padding=k_b // 2, bias=False)
        self.expand_bn = nn.BatchNorm2d(c_expand)
        self.relu = nn.ReLU()

    def forward(self, x):
        x = self.relu(self.squeeze_bn(self.squeeze(x)))
        branches = [self.relu(self.expand_bn(conv(x))) for conv in (self.expand_a, self.expand_b)]
        return torch.cat(branches, dim=1)


class FireNet(nn.Module):
    """Strided stem, five Fire modules and a 1x1 convolution as classifier."""

    def __init__(self, num_classes=10, expand_kernels=(1, 1)):
        super().__init__()

        def pool():
            return nn.MaxPool2d(3, stride=2, padding=1)

        def fire(*channels):
            return FireModule(*channels, expand_kernels=expand_kernels)

        self.features = nn.Sequential(
            nn.Conv2d(3, 96, 3, stride=2, padding=1, bias=False), nn.BatchNorm2d(96), nn.ReLU(),
            pool(), fire(96, 16, 64), fire(128, 32, 128),
            pool(), fire(256, 32, 128), fire(256, 64, 256),
            pool(), fire(512, 64, 256),
            nn.Conv2d(512, num_classes, 1, bias=False), nn.BatchNorm2d(num_classes), nn.ReLU(),
        )
        self.pool = nn.AdaptiveAvgPool2d(1)

    def forward(self, x):
        return torch.flatten(self.pool(self.features(x)), 1)


class DepthwiseSeparableConv(nn.Module):
    """3x3 depthwise + 1x1 pointwise convolution, then batch norm and activation."""

    def __init__(self, c_in, c_out, stride=1, activation=None):
        super().__init__()
        self.depthwise = nn.Conv2d(c_in, c_in, 3, stride=stride, padding=1, groups=c_in, bias=False)
        self.pointwise = nn.Conv2d(c_in, c_out, 1, bias=False)
        self.bn = nn.BatchNorm2d(c_out)
        self.activation = activation if activation is not None else nn.LeakyReLU(0.1)

    def forward(self, x):
        return self.activation(self.bn(self.pointwise(self.depthwise(x))))


# (output channels, stride) of each separable block, before width scaling.
SMALL_BLOCKS = ((32, 1), (64, 2), (64, 1), (128, 2), (128, 1))
MEDIUM_BLOCKS = SMALL_BLOCKS + ((256, 2), (256, 1))
DEEP_BLOCKS = ((16, 1), (32, 1), (32, 1), (32, 1), (64, 2), (64, 1), (64, 1), (64, 1),
               (128, 2), (128, 1), (256, 2), (256, 1))
TRANSFER_BLOCKS = ((32, 1), (32, 1), (64, 2), (64, 1), (64, 1),
                   (128, 2), (128, 1), (256, 2), (256, 1))


class SeparableNet(nn.Module):
    """MobileNet-style classifier with a width multiplier.

    ``hidden_units`` adds a second linear layer before the output (there is no
    non-linearity between the two, as in the trained version).
    """

    def __init__(self, blocks=DEEP_BLOCKS, num_classes=10, width=1.0, hidden_units=512,
                 activation=None):
        super().__init__()
        activation = activation if activation is not None else nn.LeakyReLU(0.1)
        channels = int(16 * width)
        self.stem = nn.Sequential(nn.Conv2d(3, channels, 3, padding=1, bias=False),
                                  nn.BatchNorm2d(channels), activation)
        layers = []
        for c_out, stride in blocks:
            c_out = int(c_out * width)
            layers.append(DepthwiseSeparableConv(channels, c_out, stride, activation))
            channels = c_out
        self.blocks = nn.Sequential(*layers)
        self.pool = nn.AdaptiveAvgPool2d(1)
        if hidden_units:
            hidden = int(hidden_units * width)
            self.head = nn.Sequential(nn.Linear(channels, hidden), nn.Linear(hidden, num_classes))
        else:
            self.head = nn.Linear(channels, num_classes)

    def forward(self, x):
        x = self.pool(self.blocks(self.stem(x)))
        return self.head(torch.flatten(x, 1))
