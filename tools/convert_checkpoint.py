"""Convert a training checkpoint into a slim release checkpoint (weights only) and print its SHA-256.

    python tools/convert_checkpoint.py --config configs/kaust.yaml --src outputs/kaust/best.pt \
        --dst checkpoints/iss_kaust.pth

The weights are loaded into the model with strict=True before saving, so the output is
guaranteed to match the config.
"""
import argparse
import hashlib
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from iss.models import build_model, load_weights  # noqa: E402
from iss.utils import load_config  # noqa: E402


def sha256(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--config', required=True)
    p.add_argument('--src', required=True)
    p.add_argument('--dst', required=True)
    p.add_argument('--note', default='', help='free-text note stored in the checkpoint')
    args = p.parse_args()

    cfg = load_config(args.config)
    model = build_model(cfg)
    ckpt = load_weights(model, args.src)
    epoch = ckpt.get('epoch') if isinstance(ckpt, dict) else None
    os.makedirs(os.path.dirname(args.dst) or '.', exist_ok=True)
    torch.save({'model': model.state_dict(), 'model_config': cfg['model'], 'epoch': epoch, 'note': args.note},
               args.dst)
    print('%s  %s  (%.1f MB, epoch %s)' % (sha256(args.dst), args.dst, os.path.getsize(args.dst) / 2 ** 20, epoch))


if __name__ == '__main__':
    main()
