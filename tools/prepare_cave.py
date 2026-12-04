"""Convert the CAVE multispectral dataset (31 PNG bands per scene, 400-700 nm) to one HDF5 file.

    python tools/prepare_cave.py --src /path/to/CAVE --dst datasets/CAVE/cave_ref.h5

Input:  <src>/<scene>/<scene>/<scene>_01.png ... _31.png  (official CAVE layout)
Output: HDF5 with one dataset per scene, float64 [512, 512, 31] = PNG value / 65535.
(For the 8-bit RGBA PNGs of 'watercolors_ms' the first channel is used, also divided by 65535,
exactly as in the data used for the paper.)
"""
import argparse
import glob
import os
import sys

import h5py
import numpy as np
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from iss.data.common import read_list  # noqa: E402


def load_scene(src, scene):
    pngs = sorted(glob.glob(os.path.join(src, scene, scene, '%s_*.png' % scene)))
    if len(pngs) != 31:
        raise FileNotFoundError('expected 31 PNG bands for %s, found %d' % (scene, len(pngs)))
    bands = []
    for p in pngs:
        im = np.array(Image.open(p))
        bands.append(im if im.ndim == 2 else im[..., 0])
    return np.stack(bands, axis=-1).astype(np.float64) / 65535.0


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--src', required=True)
    p.add_argument('--dst', default='datasets/CAVE/cave_ref.h5')
    p.add_argument('--scenes', default='data/splits/cave_scenes.txt')
    args = p.parse_args()
    os.makedirs(os.path.dirname(args.dst) or '.', exist_ok=True)
    scenes = read_list(args.scenes)
    with h5py.File(args.dst, 'w') as f:
        for i, scene in enumerate(scenes):
            f.create_dataset(scene, data=load_scene(args.src, scene))
            print('[%d/%d] %s' % (i + 1, len(scenes), scene))
    print('done ->', args.dst)


if __name__ == '__main__':
    main()
