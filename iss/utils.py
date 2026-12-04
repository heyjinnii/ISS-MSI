import copy
import logging
import os
import random

import numpy as np
import torch
import yaml


def load_config(path, overrides=None):
    """Load a YAML config. ``overrides`` is a list of 'a.b.c=value' strings."""
    with open(path) as f:
        cfg = yaml.safe_load(f)
    for item in overrides or []:
        key, value = item.split('=', 1)
        node = cfg
        *parents, last = key.split('.')
        for p in parents:
            node = node.setdefault(p, {})
        node[last] = yaml.safe_load(value)
    return cfg


def parse_overrides(rest, parser):
    """Turn leftover CLI arguments '--a.b value' into config overrides 'a.b=value'."""
    if len(rest) % 2:
        parser.error('config overrides must be given as "--key value" pairs: %s' % ' '.join(rest))
    overrides = []
    for key, value in zip(rest[::2], rest[1::2]):
        if not key.startswith('--'):
            parser.error('unexpected argument %s' % key)
        overrides.append('%s=%s' % (key[2:], value))
    return overrides


def set_seed(seed):
    if seed is None:
        return
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def get_logger(log_file=None, name='iss'):
    logger = logging.getLogger(name)
    logger.setLevel(logging.INFO)
    logger.handlers.clear()
    fmt = logging.Formatter('[%(asctime)s] %(message)s', '%Y-%m-%d %H:%M:%S')
    sh = logging.StreamHandler()
    sh.setFormatter(fmt)
    logger.addHandler(sh)
    if log_file:
        os.makedirs(os.path.dirname(log_file) or '.', exist_ok=True)
        fh = logging.FileHandler(log_file)
        fh.setFormatter(fmt)
        logger.addHandler(fh)
    return logger


def ae_statistics(values):
    """Summary statistics of angular errors (degrees)."""
    v = np.asarray(values, dtype=np.float64)
    return {
        'n': int(v.size),
        'mean': float(v.mean()),
        'std': float(v.std()),             # population std (numpy default)
        'std_sample': float(v.std(ddof=1)) if v.size > 1 else float('nan'),
        'p25': float(np.percentile(v, 25)),
        'median': float(np.median(v)),
        'p75': float(np.percentile(v, 75)),
        'max': float(v.max()),
    }


def format_stats(name, s):
    return ('{:<10s} n={:<4d} mean={:.2f}  std={:.2f} (sample std={:.2f})  '
            '25%={:.2f}  median={:.2f}  75%={:.2f}'.format(
                name, s['n'], s['mean'], s['std'], s['std_sample'], s['p25'], s['median'], s['p75']))


def dump_config(cfg, path):
    os.makedirs(os.path.dirname(path) or '.', exist_ok=True)
    with open(path, 'w') as f:
        yaml.safe_dump(copy.deepcopy(cfg), f, sort_keys=False)
