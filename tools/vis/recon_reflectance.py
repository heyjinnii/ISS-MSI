"""Visualise reconstructed surface reflectance (Fig. 6 style).

For each image: GT reflectance and reconstructed reflectance rendered to sRGB with the
CIE 1931 2-degree colour matching functions, followed by the reconstructed reflectance at
450/500/550/600/650 nm.

    python tools/test.py --config configs/kaust_recon_fig6.yaml --ckpt checkpoints/iss_recon_fig6.pth \
        --test_set kaust cave --save_outputs ...
    python tools/vis/recon_reflectance.py --outputs outputs/kaust_recon_fig6/test/kaust_outputs.h5
"""
import argparse
import os

import colour
import h5py
import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

BANDS_NM = (450, 500, 550, 600, 650)


def render_srgb(cube, wl):
    """cube [C, H, W] spectral reflectance -> sRGB [H, W, 3] in [0, 1]."""
    cmfs = colour.MSDS_CMFS['CIE 1931 2 Degree Standard Observer'].copy().align(
        colour.SpectralShape(int(wl[0]), int(wl[-1]), int(wl[1] - wl[0]))).values
    cube = np.clip(cube, 0, None)
    xyz = np.einsum('chw,cj->hwj', cube / cube.max(), cmfs)
    xyz = xyz / xyz.max()
    rgb = colour.XYZ_to_sRGB(xyz, chromatic_adaptation_transform='XYZ Scaling')
    rgb = np.clip(rgb, 0, None)
    return np.clip(rgb / rgb.max(), 0, 1)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--outputs', required=True)
    p.add_argument('--out_dir', default='outputs/vis/reflectance')
    p.add_argument('--names', nargs='*', default=None)
    args = p.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)

    f = h5py.File(args.outputs, 'r')
    for name in args.names or list(f.keys()):
        rec = np.array(f[name]['recon_reflectance'])
        wl = np.arange(400, 400 + 10 * rec.shape[0], 10)
        panels = []
        if 'gt_reflectance' in f[name]:
            panels.append(('R GT', render_srgb(np.array(f[name]['gt_reflectance']), wl)))
        panels.append(('R recon', render_srgb(rec, wl)))
        rec_n = np.clip(rec, 0, None) / max(rec.max(), 1e-12)
        for nm in BANDS_NM:
            idx = int(np.argmin(np.abs(wl - nm)))
            panels.append(('%d nm' % nm, rec_n[idx]))
        fig, axes = plt.subplots(1, len(panels), figsize=(2.2 * len(panels), 2.4))
        for ax, (title, im) in zip(axes, panels):
            ax.imshow(im, cmap=None if im.ndim == 3 else 'gray', vmin=0, vmax=1)
            ax.set_title(title, fontsize=9)
            ax.axis('off')
        plt.tight_layout()
        plt.savefig(os.path.join(args.out_dir, '%s.png' % name), dpi=200)
        plt.close(fig)
    print('saved figures ->', args.out_dir)


if __name__ == '__main__':
    main()
