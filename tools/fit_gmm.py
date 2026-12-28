"""Fit (or export) the GMM parameters of the SU block.

Fit with EM on the training images (one full-covariance GMM per randomly cropped training
image, averaged into 50 parameter slots; see Sec. 3.2):
    python tools/fit_gmm.py --config configs/kaust.yaml --data.kaust_root /path/to/KAUST

Export the exact GMM parameters stored in a released checkpoint (to train from the same
initialization as the paper models):
    python tools/fit_gmm.py --config configs/kaust.yaml --from_ckpt checkpoints/iss_kaust.pth

The output path is ``model.gmm_params`` of the config unless --out is given.
tools/train.py runs the fitting automatically when the file does not exist.
"""
import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from iss.data import build_train_val  # noqa: E402
from iss.models import build_model, fit_gmm_params, load_weights  # noqa: E402
from iss.utils import load_config, parse_overrides, set_seed  # noqa: E402


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--config', required=True)
    p.add_argument('--from_ckpt', default=None)
    p.add_argument('--out', default=None)
    args, rest = p.parse_known_args()
    cfg = load_config(args.config, parse_overrides(rest, p))
    out = args.out or cfg['model']['gmm_params']
    os.makedirs(os.path.dirname(out) or '.', exist_ok=True)

    model = build_model(cfg)
    if args.from_ckpt:
        load_weights(model, args.from_ckpt)
    else:
        set_seed(cfg.get('seed'))
        train_set, _ = build_train_val(cfg)
        print('fitting K=%d GMMs on %d training images ...' % (cfg['model']['n_endmembers'], len(train_set)))
        images = (train_set[i]['image'].numpy() for i in range(len(train_set)))
        model.gmm.set_params(**fit_gmm_params(images, cfg['model']['n_endmembers'],
                                              num_slots=model.gmm.num_slots))
    model.gmm.save_params(out)
    print('saved ->', out)


if __name__ == '__main__':
    main()
