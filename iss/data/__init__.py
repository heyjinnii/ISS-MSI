import os

from .beyondrgb import BeyondRGB, subset_of
from .common import read_list
from .kaust import KAUSTTrain, KAUSTVal, MixedIllumTestSet, RelitTestSet

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
TEST_SETS = ('kaust', 'cave', 'kaust_random', 'cave_random', 'beyondrgb')


def _repo_path(p):
    return p if os.path.isabs(p) else os.path.join(REPO_ROOT, p)


def _paths(cfg):
    d = cfg['data']
    return d, _repo_path(d.get('splits', 'data/splits')), _repo_path(d.get('illuminants', 'data/illuminants'))


def build_train_val(cfg):
    d, splits, illum = _paths(cfg)
    kind = d['dataset']
    if kind in ('kaust', 'kaust_random'):
        mix = 'pair' if kind == 'kaust_random' else 'none'
        train = KAUSTTrain(d['kaust_root'], read_list(os.path.join(splits, 'kaust_train_scenes.txt')),
                           os.path.join(illum, 'KAUST_train_illum.hdf5'), mix=mix)
        val = KAUSTVal(d['kaust_root'], read_list(os.path.join(splits, 'kaust_val_scenes.txt')),
                       os.path.join(illum, 'KAUST_val_illum.hdf5'), mix=mix)
    elif kind == 'beyondrgb':
        train = BeyondRGB(d['beyondrgb_root'], 'train')
        val = BeyondRGB(d['beyondrgb_root'], 'val')
    else:
        raise ValueError('unknown dataset: %s' % kind)
    return train, val


def build_test(cfg, name):
    d, splits, illum = _paths(cfg)
    if name == 'kaust':
        return RelitTestSet('kaust', read_list(os.path.join(splits, 'kaust_test_images.txt')),
                            os.path.join(illum, 'KAUST_test_val_illum.hdf5'), kaust_root=d['kaust_root'])
    if name == 'cave':
        return RelitTestSet('cave', read_list(os.path.join(splits, 'cave_test_images.txt')),
                            os.path.join(illum, 'KAUST_test_val_illum.hdf5'), cave_ref=d['cave_ref'])
    if name == 'kaust_random':
        return MixedIllumTestSet('kaust', read_list(os.path.join(splits, 'kaust_random_test.txt')),
                                 os.path.join(illum, 'KAUST_test_illum.hdf5'), kaust_root=d['kaust_root'])
    if name == 'cave_random':
        return MixedIllumTestSet('cave', read_list(os.path.join(splits, 'cave_random_test.txt')),
                                 os.path.join(illum, 'KAUST_test_illum.hdf5'), cave_ref=d['cave_ref'])
    if name == 'beyondrgb':
        return BeyondRGB(d['beyondrgb_root'], 'test')
    raise ValueError('unknown test set: %s (choose from %s)' % (name, ', '.join(TEST_SETS)))
