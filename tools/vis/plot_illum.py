"""Plot ground-truth vs. estimated illuminant spectra (Fig. 5 / Fig. S1 style).

    python tools/test.py ... --save_outputs            # writes <test_set>_outputs.h5
    python tools/vis/plot_illum.py --outputs outputs/beyondrgb/test/beyondrgb_outputs.h5 \
        --out_dir outputs/vis/illum [--compare other_method.h5 --compare_label PWIR] [--names a b c]

``--compare`` takes an HDF5 file with the same group names and an 'est_illum' dataset.
"""
import argparse
import os

import h5py
import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402


def wavelengths(n_bands):
    return {31: np.arange(400, 701, 10), 36: np.arange(380, 731, 10)}.get(n_bands, np.arange(n_bands))


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--outputs', required=True)
    p.add_argument('--out_dir', default='outputs/vis/illum')
    p.add_argument('--compare', default=None)
    p.add_argument('--compare_label', default='Other')
    p.add_argument('--names', nargs='*', default=None, help='subset of image names to plot')
    args = p.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)

    f = h5py.File(args.outputs, 'r')
    cmp = h5py.File(args.compare, 'r') if args.compare else None
    for name in args.names or list(f.keys()):
        gt = np.array(f[name]['gt_illum']).reshape(-1)
        est = np.array(f[name]['est_illum']).reshape(-1)
        wl = wavelengths(gt.size)
        plt.figure(figsize=(4, 3))
        plt.plot(wl, gt / gt.max(), 'k-', lw=2, label='GT')
        if cmp is not None and name in cmp:
            c = np.array(cmp[name]['est_illum']).reshape(-1)
            plt.plot(wavelengths(c.size), c / c.max(), 'g-.', lw=1.5, label=args.compare_label)
        plt.plot(wl, est / est.max(), 'r--', lw=1.5, label='Ours')
        plt.xlabel('Wavelength (nm)')
        plt.ylabel('Relative power')
        plt.ylim(0, 1.05)
        plt.legend(frameon=False)
        plt.tight_layout()
        plt.savefig(os.path.join(args.out_dir, '%s.png' % name), dpi=200)
        plt.close()
    print('saved plots ->', args.out_dir)


if __name__ == '__main__':
    main()
