import math
import os
import random

import h5py
import numpy as np
import torch
from skimage.transform import resize


def read_list(path):
    """Read a text list; tab-separated lines are returned as tuples."""
    with open(path) as f:
        rows = [line.rstrip('\n') for line in f if line.strip() and not line.startswith('#')]
    return [tuple(r.split('\t')) if '\t' in r else r for r in rows]


def load_illuminants(path):
    """Load an illuminant HDF5 file -> (ordered names, {name: float32 [bands]} normalized to max 1)."""
    with h5py.File(path, 'r') as f:
        names = list(f.keys())
        spectra = {}
        for n in names:
            s = np.array(f[n]).astype(np.float32).reshape(-1)
            spectra[n] = s / s.max()
    return names, spectra


def mix_illuminants(s1, s2, p):
    s = p * s1 + (1 - p) * s2
    return s / s.max()


def random_crop(cube):
    """Random-scale square crop resized to 256x256 (training augmentation).

    The crop size is drawn log-uniformly in [0.1, 1] x min(H, W) (at least 128 px) of the
    original image and taken from the image resized to 512x512.
    """
    scale = math.exp(random.random() * math.log(1.0 / 0.1)) * 0.1
    Y, X, _ = np.shape(cube)
    cube = resize(cube, (512, 512))
    cropsize = min(max(int(round(min(X, Y) * scale)), 128), min(X, Y))
    x = random.randint(0, cube.shape[1] - cropsize)
    y = random.randint(0, cube.shape[0] - cropsize)
    crop = cube[y:y + cropsize, x:x + cropsize, :]
    return resize(crop, (256, 256))


def relight(reflectance, illum):
    """I = R * L (per band), max-normalized. reflectance [H, W, C], illum [C]."""
    image = (reflectance * 255) * (illum * 255)
    return image / image.max()


def to_tensor_chw(arr):
    return torch.tensor(np.ascontiguousarray(arr.transpose((2, 0, 1))), dtype=torch.float32)


class H5Cache:
    """Lazily opened HDF5 handles (one per worker process)."""

    def __init__(self):
        self._files = {}

    def get(self, path):
        pid = os.getpid()
        key = (pid, path)
        if key not in self._files:
            self._files[key] = h5py.File(path, 'r')
        return self._files[key]

    def __getstate__(self):
        return {'_files': {}}
