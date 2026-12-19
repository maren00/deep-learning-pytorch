"""SVHN cropped digits (.mat files) and the augmentations used for training."""
import random

import scipy.io as sio
import torch
from PIL import Image
from torchvision import transforms as tf


class SVHN(torch.utils.data.Dataset):
    """Images and labels from a cropped-digit .mat file.

    Labels are shifted to start at 0. SVHN stores digit 0 as label 10, so on the full
    dataset class ``c`` is digit ``(c + 1) % 10``.
    """

    def __init__(self, mat_path, transform=None):
        content = sio.loadmat(mat_path)
        self.images = content["X"]
        labels = content["y"].squeeze()
        self.labels = labels - labels.min()
        self.transform = transform

    def __len__(self):
        return self.images.shape[3]

    def __getitem__(self, index):
        image = Image.fromarray(self.images[:, :, :, index])
        if self.transform is not None:
            image = self.transform(image)
        return image, int(self.labels[index])


def random_channel_swap(image, probability=0.2):
    """Reverse the colour channels (RGB -> BGR) with the given probability."""
    return image[[2, 1, 0]] if random.random() < probability else image


def make_transforms(rotation=0, channel_swap=True):
    """Return (train, test) transforms. Both scale pixels to [-1, 1]."""
    normalise = [tf.ToTensor(), tf.Normalize(mean=[0.5], std=[0.5])]
    train = ([tf.RandomRotation((-rotation, rotation))] if rotation else []) + normalise
    if channel_swap:
        train = train + [tf.Lambda(random_channel_swap)]
    return tf.Compose(train), tf.Compose(normalise)
