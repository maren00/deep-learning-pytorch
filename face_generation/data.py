"""Loader for grey-scale face crops stored in a .mat file."""
import scipy.io as sio
import torch


class FaceImages(torch.utils.data.Dataset):
    """Images from key ``X`` with shape (64, 64, 1, N) and type uint8, scaled to [0, 1]."""

    def __init__(self, mat_path):
        self.images = sio.loadmat(mat_path)["X"]

    def __len__(self):
        return self.images.shape[3]

    def __getitem__(self, index):
        return torch.from_numpy(self.images[:, :, 0, index].copy()).float().div(255).unsqueeze(0)
