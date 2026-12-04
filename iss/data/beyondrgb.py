"""BeyondRGB real-world MS dataset (Glatt et al., WACV 2024), Sec. 4.2.

Expected files under ``beyondrgb_root`` (see tools/prepare_beyondrgb.py):
    beyondRGB_{train,val,test}_image.hdf5   key -> MS cube [H, W, 16] (raw values in [0, 1023])
    beyondRGB_{train,val,test}_illum.hdf5   key + '_L' -> illuminant spectrum [36, 1] (380-730 nm, 10 nm)
Keys start with 'clb_' (Lab) or 'outdoor_' (Field). The 16th sensor channel is not used,
so the network input has 15 channels.
"""
import os

import numpy as np
import torch
from skimage.transform import resize
from torch.utils.data import Dataset

from .common import H5Cache, random_crop, to_tensor_chw

DROP_CHANNEL = 15


class BeyondRGB(Dataset):
    def __init__(self, root, split, train=None, keys=None):
        self.split = split
        self.train = (split == 'train') if train is None else train
        self.image_path = os.path.join(root, 'beyondRGB_%s_image.hdf5' % split)
        self.illum_path = os.path.join(root, 'beyondRGB_%s_illum.hdf5' % split)
        self.h5 = H5Cache()
        if keys is None:
            import h5py
            with h5py.File(self.image_path, 'r') as f:
                keys = list(f.keys())
        self.keys = list(keys)

    def __len__(self):
        return len(self.keys)

    def __getitem__(self, index):
        key = self.keys[index]
        illum = np.array(self.h5.get(self.illum_path)[key + '_L'], dtype=np.float32).reshape(-1)
        illum = illum / illum.max()
        image = np.array(self.h5.get(self.image_path)[key])
        if self.train:
            image = np.delete(image, DROP_CHANNEL, axis=2).astype(np.float32)
            x = random_crop(image)
        else:
            image = resize(image, (256, 256)).astype(np.float32)
            image = np.delete(image, DROP_CHANNEL, axis=2)
            x = resize(image, (256, 256))
        x = np.clip(x, 0, x.max())
        x = x / x.max()
        return {'image': to_tensor_chw(x), 'illum': torch.tensor(illum, dtype=torch.float32), 'name': key}


def subset_of(name):
    """'Lab' for 'clb_*' keys, 'Field' for 'outdoor_*' keys."""
    if name.startswith('clb'):
        return 'Lab'
    if name.startswith('outdoor'):
        return 'Field'
    return 'Other'
