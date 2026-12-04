"""Train ISS.

Examples:
    python tools/train.py --config configs/kaust.yaml --data.kaust_root /path/to/KAUST
    python tools/train.py --config configs/beyondrgb.yaml --data.beyondrgb_root /path/to/BeyondRGB
    python tools/train.py --config configs/kaust_random_finetune.yaml \
        --data.kaust_root /path/to/KAUST --train.init_checkpoint checkpoints/iss_kaust.pth
"""
import argparse
import os
import sys

import torch
from torch.utils.data import DataLoader

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from iss.data import build_train_val  # noqa: E402
from iss.engine import Trainer  # noqa: E402
from iss.models import build_model, fit_gmm_params, load_weights  # noqa: E402
from iss.utils import dump_config, get_logger, load_config, parse_overrides, set_seed  # noqa: E402


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--config', required=True)
    p.add_argument('--out_dir', default=None, help='default: outputs/<config name>')
    p.add_argument('--resume', default=None, help='path to last.pt to resume training')
    p.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    args, rest = p.parse_known_args()
    return args, parse_overrides(rest, p)  # any '--a.b value' pair overrides the config


def init_gmm(model, cfg, train_set, logger):
    """Initialise the GMM of the SU block (EM fit on the training images) and freeze it."""
    path = cfg['model'].get('gmm_params')
    if path and os.path.exists(path):
        model.gmm.load_params(path)
        logger.info('loaded GMM parameters from %s', path)
    else:
        logger.info('fitting GMM (K=%d) on %d training images ...', cfg['model']['n_endmembers'], len(train_set))
        images = (train_set[i]['image'].numpy() for i in range(len(train_set)))
        params = fit_gmm_params(images, cfg['model']['n_endmembers'], num_slots=model.gmm.num_slots)
        model.gmm.set_params(**params)
        if path:
            os.makedirs(os.path.dirname(path) or '.', exist_ok=True)
            model.gmm.save_params(path)
            logger.info('saved GMM parameters to %s', path)


def main():
    args, overrides = parse_args()
    cfg = load_config(args.config, overrides)
    name = os.path.splitext(os.path.basename(args.config))[0]
    out_dir = args.out_dir or os.path.join('outputs', name)
    os.makedirs(out_dir, exist_ok=True)
    logger = get_logger(os.path.join(out_dir, 'train.log'))
    dump_config(cfg, os.path.join(out_dir, 'config.yaml'))
    set_seed(cfg.get('seed'))

    train_set, val_set = build_train_val(cfg)
    logger.info('train %d / val %d images', len(train_set), len(val_set))

    model = build_model(cfg)
    init_ckpt = cfg['train'].get('init_checkpoint')
    if init_ckpt:
        load_weights(model, init_ckpt)
        logger.info('initialised all weights (incl. GMM) from %s', init_ckpt)
    elif not args.resume:
        init_gmm(model, cfg, train_set, logger)
    model.gmm.freeze()
    model.to(args.device)

    t = cfg['train']
    train_loader = DataLoader(train_set, batch_size=t['batch_size'], shuffle=True, num_workers=t['num_workers'])
    val_loader = DataLoader(val_set, batch_size=t['batch_size'], shuffle=False, num_workers=t['num_workers'])
    trainer = Trainer(cfg, model, train_loader, val_loader, args.device, out_dir, logger)
    if args.resume:
        trainer.resume(args.resume)
    trainer.fit()
    logger.info('done. best checkpoint: %s', os.path.join(out_dir, 'best.pt'))


if __name__ == '__main__':
    main()
