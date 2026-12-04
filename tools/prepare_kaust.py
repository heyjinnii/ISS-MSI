"""Prepare the KAUST reflectance dataset for training/testing.

The training and validation scenes contain a white reference tile, which is masked out
(set to ~0) using corner coordinates annotated by the authors (data/kaust_white_ref_coords.txt).
Test scenes are used as they are.

    python tools/prepare_kaust.py --src /path/to/KAUST/h5_files --dst datasets/KAUST

Input:  <src>/<scene>.h5 for all scenes listed in data/splits/kaust_*_scenes.txt
Output: <dst>/masked/train/<scene>_masked.h5, <dst>/masked/val/<scene>_masked.h5, <dst>/test/<scene>.h5
"""
import argparse
import os
import shutil
import sys

import cv2
import h5py
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from iss.data.common import read_list  # noqa: E402


def white_ref_mask(shape_hw, coords, eps=1e-5):
    """Mask that is ~1 everywhere except inside the white-reference quadrilateral (eps)."""
    coords = np.array(coords, dtype=np.int64).reshape(-1, 2)[:, ::-1].copy()
    coords[:, 0] = np.clip(coords[:, 0], 0, shape_hw[0])
    coords[:, 1] = np.clip(coords[:, 1], 0, shape_hw[1])
    mask = np.ones(shape_hw, dtype=np.float32) + eps
    cv2.fillPoly(mask, [coords.astype(np.int32).reshape((-1, 1, 2))], eps)
    return mask


def mask_scene(src, dst, coords):
    with h5py.File(src, 'r') as f:
        key = list(f.keys())[0]
        data = np.moveaxis(np.array(f[key]), 0, -1)        # [H, W, C]
    masked = data * white_ref_mask(data.shape[:2], coords)[:, :, np.newaxis]
    with h5py.File(dst, 'w') as f:
        f.create_dataset(key, data=np.moveaxis(masked, -1, 0))


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--src', required=True, help='directory with the original KAUST <scene>.h5 files')
    p.add_argument('--dst', default='datasets/KAUST')
    p.add_argument('--splits', default='data/splits')
    p.add_argument('--coords', default='data/kaust_white_ref_coords.txt')
    p.add_argument('--symlink_test', action='store_true', help='symlink test scenes instead of copying')
    args = p.parse_args()

    coords = {scene: [int(v) for v in c.split(',')] for scene, c in read_list(args.coords)}
    for split in ('train', 'val'):
        out_dir = os.path.join(args.dst, 'masked', split)
        os.makedirs(out_dir, exist_ok=True)
        scenes = read_list(os.path.join(args.splits, 'kaust_%s_scenes.txt' % split))
        for i, scene in enumerate(scenes):
            mask_scene(os.path.join(args.src, scene + '.h5'),
                       os.path.join(out_dir, scene + '_masked.h5'), coords[scene])
            print('[%s %d/%d] %s' % (split, i + 1, len(scenes), scene))
    out_dir = os.path.join(args.dst, 'test')
    os.makedirs(out_dir, exist_ok=True)
    for scene in read_list(os.path.join(args.splits, 'kaust_test_scenes.txt')):
        src, dst = os.path.join(args.src, scene + '.h5'), os.path.join(out_dir, scene + '.h5')
        if args.symlink_test:
            if not os.path.exists(dst):
                os.symlink(os.path.abspath(src), dst)
        else:
            shutil.copyfile(src, dst)
    print('done ->', args.dst)


if __name__ == '__main__':
    main()
