"""Evaluate an ISS checkpoint and report angular-error statistics.

Examples:
    python tools/test.py --config configs/kaust.yaml --ckpt checkpoints/iss_kaust.pth \
        --test_set kaust cave --data.kaust_root /path/to/KAUST --data.cave_ref /path/to/cave_ref.h5
    python tools/test.py --config configs/beyondrgb.yaml --ckpt checkpoints/iss_beyondrgb.pth \
        --test_set beyondrgb --data.beyondrgb_root /path/to/BeyondRGB

Keep --batch_size 50 (default) to reproduce the paper numbers exactly: the i-th image of a
batch uses the i-th GMM parameter slot (see README, implementation notes).
"""
import argparse
import os
import sys

import torch
from torch.utils.data import DataLoader

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from iss.data import TEST_SETS, build_test, subset_of  # noqa: E402
from iss.engine import run_test  # noqa: E402
from iss.models import build_model, load_weights  # noqa: E402
from iss.utils import ae_statistics, format_stats, load_config, parse_overrides  # noqa: E402


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--config', required=True)
    p.add_argument('--ckpt', required=True)
    p.add_argument('--test_set', nargs='+', required=True, choices=TEST_SETS)
    p.add_argument('--out_dir', default=None, help='default: outputs/<config name>/test')
    p.add_argument('--batch_size', type=int, default=50)
    p.add_argument('--num_workers', type=int, default=8)
    p.add_argument('--save_outputs', action='store_true', help='write per-image outputs to an HDF5 file')
    p.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    args, rest = p.parse_known_args()
    cfg = load_config(args.config, parse_overrides(rest, p))
    name = os.path.splitext(os.path.basename(args.config))[0]
    out_dir = args.out_dir or os.path.join('outputs', name, 'test')
    os.makedirs(out_dir, exist_ok=True)

    model = build_model(cfg)
    load_weights(model, args.ckpt)
    model.to(args.device)

    for test_set in args.test_set:
        dataset = build_test(cfg, test_set)
        loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers)
        h5 = os.path.join(out_dir, '%s_outputs.h5' % test_set) if args.save_outputs else None
        df = run_test(model, loader, args.device, save_h5=h5)
        csv = os.path.join(out_dir, '%s_results.csv' % test_set)
        df.to_csv(csv, index=False)
        print('\n[%s] %d images -> %s' % (test_set, len(df), csv))
        print(format_stats('all', ae_statistics(df['AE'])))
        if test_set == 'beyondrgb':
            for subset in ('Lab', 'Field'):
                sel = df[df['name'].map(subset_of) == subset]
                print(format_stats(subset, ae_statistics(sel['AE'])))


if __name__ == '__main__':
    main()
