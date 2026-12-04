"""KAUST / CAVE spectral reflectance datasets relit with standard illuminants (Sec. 4.1).

Directory layout expected under ``kaust_root`` (see tools/prepare_kaust.py):
    masked/train/<scene>_masked.h5   training scenes (white reference masked)
    masked/val/<scene>_masked.h5     validation scenes (white reference masked)
    test/<scene>.h5                  test scenes
Each scene file holds one dataset [34, 512, 512]; the first 31 bands (400-700 nm) are used.

CAVE (test only) is read from ``cave_ref`` written by tools/prepare_cave.py.
"""
import os
import random

import numpy as np
import torch
from skimage.transform import resize
from torch.utils.data import Dataset

from .common import H5Cache, load_illuminants, mix_illuminants, random_crop, read_list, relight, to_tensor_chw


def read_kaust_scene(h5, n_bands=31):
    data = np.array(h5[list(h5.keys())[0]]).astype(np.float32)[:n_bands]
    return np.transpose(data, (2, 1, 0))


class _KAUSTBase(Dataset):
    def __init__(self, kaust_root, split, scenes, illum_file):
        self.root = kaust_root
        self.split = split
        self.scenes = list(scenes)
        self.illum_names, self.illums = load_illuminants(illum_file)
        self.h5 = H5Cache()

    def scene_path(self, scene):
        if self.split == 'test':
            return os.path.join(self.root, 'test', scene + '.h5')
        return os.path.join(self.root, 'masked', self.split, scene + '_masked.h5')

    def load_scene(self, scene):
        return read_kaust_scene(self.h5.get(self.scene_path(scene)))


class KAUSTTrain(_KAUSTBase):
    """Random illuminant per sample; random-scale crop to 256x256.

    mix='none': one random training illuminant (main model).
    mix='pair': 0.5/0.5 mixture of illuminant[index % n] and a random one (Sec. S4).
    """

    def __init__(self, kaust_root, scenes, illum_file, mix='none'):
        super().__init__(kaust_root, 'train', scenes, illum_file)
        self.mix = mix

    def __len__(self):
        return len(self.scenes)

    def __getitem__(self, index):
        scene = self.scenes[index]
        ref = resize(self.load_scene(scene), (512, 512))
        if self.mix == 'none':
            name = self.illum_names[random.randrange(0, len(self.illum_names))]
            illum = self.illums[name]
        else:
            n1 = self.illum_names[index % len(self.illum_names)]
            n2 = self.illum_names[random.randrange(0, len(self.illum_names))]
            name = n1 + '+' + n2
            illum = mix_illuminants(self.illums[n1], self.illums[n2], 0.5)
        image = relight(ref, illum)
        crop = random_crop(image)
        x = np.clip(crop, 0, crop.max())
        x = x / x.max()
        return {'image': to_tensor_chw(x), 'illum': torch.tensor(illum, dtype=torch.float32),
                'name': scene + '_' + name}


class KAUSTVal(_KAUSTBase):
    """Validation scenes resized to 256x256.

    mix='none': scene i uses validation illuminant i % n (one image per scene).
    mix='pair': every (scene, illuminant) pair, mixed 0.5/0.5 with a random validation illuminant.
    """

    def __init__(self, kaust_root, scenes, illum_file, mix='none'):
        super().__init__(kaust_root, 'val', scenes, illum_file)
        self.mix = mix

    def __len__(self):
        n = len(self.scenes)
        return n if self.mix == 'none' else n * len(self.illum_names)

    def __getitem__(self, index):
        if self.mix == 'none':
            scene = self.scenes[index]
            name = self.illum_names[index % len(self.illum_names)]
            illum = self.illums[name]
        else:
            scene = self.scenes[index // len(self.illum_names)]
            n1 = self.illum_names[index % len(self.illum_names)]
            n2 = self.illum_names[random.randrange(0, len(self.illum_names))]
            name = n1 + '+' + n2
            illum = mix_illuminants(self.illums[n1], self.illums[n2], 0.5)
        ref = resize(self.load_scene(scene), (256, 256))
        image = relight(ref, illum)
        x = image / image.max()
        return {'image': to_tensor_chw(x), 'illum': torch.tensor(illum, dtype=torch.float32),
                'name': scene + '_' + name}


class RelitTestSet(Dataset):
    """Standard-illuminant test set (Tab. 1): every (scene, illuminant) pair of a list file.

    The image is relit at full resolution and then resized to 256x256, which is identical to
    the pre-computed test files used for the paper. The list order is the evaluation order.
    """

    def __init__(self, kind, items, illum_file, kaust_root=None, cave_ref=None):
        assert kind in ('kaust', 'cave')
        self.kind = kind
        self.items = list(items)
        self.kaust_root = kaust_root
        self.cave_ref = cave_ref
        _, self.illums = load_illuminants(illum_file)
        self.h5 = H5Cache()

    def __len__(self):
        return len(self.items)

    def load_reflectance(self, scene, normalize=True):
        if self.kind == 'kaust':
            return read_kaust_scene(self.h5.get(os.path.join(self.kaust_root, 'test', scene + '.h5')))
        ref = np.array(self.h5.get(self.cave_ref)[scene]).astype(np.float32)
        return ref / ref.max() if normalize else ref

    def __getitem__(self, index):
        scene, illum_name = self.items[index]
        ref = self.load_reflectance(scene)
        illum = self.illums[illum_name]
        image = relight(ref, illum)
        x = resize(image, (256, 256))
        x = x / x.max()
        gt_ref = resize(ref, (256, 256))
        gt_ref = gt_ref / gt_ref.max()
        return {'image': to_tensor_chw(x), 'illum': torch.tensor(illum, dtype=torch.float32),
                'name': scene + '_' + illum_name, 'reflectance': to_tensor_chw(gt_ref)}


class MixedIllumTestSet(RelitTestSet):
    """Random two-illuminant mixtures (Sec. S4). Items: (scene, illum1, illum2, proportion)."""

    def __getitem__(self, index):
        scene, n1, n2, p = self.items[index]
        p = float(p)
        illum = mix_illuminants(self.illums[n1], self.illums[n2], p)
        ref = resize(self.load_reflectance(scene, normalize=False), (256, 256))
        if self.kind == 'cave':
            ref = ref / ref.max()
        image = relight(ref, illum)
        x = image / image.max()
        return {'image': to_tensor_chw(x), 'illum': torch.tensor(illum, dtype=torch.float32),
                'name': '%s_%s_%.1f_%s_%.1f' % (scene, n1, p, n2, 1 - p),
                'reflectance': to_tensor_chw(ref / ref.max())}
