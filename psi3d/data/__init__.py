import torch
import numpy as np
from typing import Callable, Optional
from torch.utils.data import DataLoader
from torchvision.datasets import VisionDataset
import scipy.io
import os

__DATASET__ = {}

def register_dataset(name: str):
    def wrapper(cls):
        if __DATASET__.get(name, None):
            raise NameError(f"Name {name} is already registered!")
        __DATASET__[name] = cls
        return cls
    return wrapper

def get_dataset(name: str, root: str, **kwargs):
    if __DATASET__.get(name, None) is None:
        raise NameError(f"Dataset {name} is not defined.")
    return __DATASET__[name](root=root, **kwargs)

def get_dataloader(
        dataset: VisionDataset,
        batch_size: int,
        num_workers: int,
        train: bool
    ):
    return DataLoader(
        dataset,
        batch_size,
        shuffle=train,
        num_workers=num_workers,
        drop_last=train
    )

@register_dataset(name='oct')
class OCTDataset(VisionDataset):
    def __init__(self, root: str, which: str, transform: Optional[Callable] = None, sliding_window_indices: Optional[list] = None):
        super().__init__(root, transform=transform)
        self.which = which
        self.fpath = root + f'/b{which}.mat'
        print(f"Loading file from {self.fpath}")
        assert os.path.exists(self.fpath), "File does not exist. Check the root."

        mat_data = scipy.io.loadmat(self.fpath)
        self.volume = mat_data['big_block'].astype(np.float32) / 255.0

        self.volume = np.transpose(self.volume, (2, 0, 1))

        self.sliding_window_indices = sliding_window_indices

        self.norm_params = {}
        for idx in range(self.volume.shape[0]):
            img = self.volume[idx, :, :].T
            self.norm_params[idx] = (img.min(), img.max())

    @property
    def display_name(self):
        return f'oct_{self.which}'

    def __len__(self):
        return self.volume.shape[0]

    def _load_image(self, index: int):
        """Helper function to load and process a single image."""
        img = self.volume[index, :, :].T
        img_min, img_max = self.norm_params[index]
        img = (img - img_min) / (img_max - img_min + 1e-8)
        img = torch.from_numpy(img).unsqueeze(0)
        if self.transform is not None:
            img = self.transform(img)
        return img

    def __getitem__(self, index: int):

        return self._load_image(index)

    def get_sliding_window_batch(self, batch_idx: int):
        """Get a batch of images for sliding window reconstruction."""
        start_idx, end_idx = self.sliding_window_indices[batch_idx]
        print(f"DEBUG: Loading sliding window batch {batch_idx}: indices {start_idx}-{end_idx} ({end_idx-start_idx+1} images)")
        batch_images = [self._load_image(i) for i in range(start_idx, end_idx + 1)]
        print(f"DEBUG: Loaded batch {batch_idx} with shape: {torch.stack(batch_images, dim=0).shape}")
        return torch.stack(batch_images, dim=0)
