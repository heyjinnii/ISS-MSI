"""Generate the random two-illuminant test lists of Sec. S4 (deterministic, seeded).

For every test scene and every test illuminant L1, a second test illuminant L2 is drawn at
random and mixed as p*L1 + (1-p)*L2 with p in {0.3, ..., 0.7}.

Note: the lists used for the paper were drawn on the fly without a fixed seed, so numbers
obtained with these lists can differ slightly from Tab. S4.

    python tools/make_random_illum_lists.py --seed 0
"""
import argparse
import os
import random
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from iss.data.common import load_illuminants, read_list  # noqa: E402


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--splits', default='data/splits')
    p.add_argument('--illuminants', default='data/illuminants/KAUST_test_illum.hdf5')
    args = p.parse_args()

    names, _ = load_illuminants(args.illuminants)
    for kind, scene_list in (('kaust', 'kaust_test_scenes.txt'), ('cave', 'cave_scenes.txt')):
        rng = random.Random('%s-%d' % (kind, args.seed))
        scenes = read_list(os.path.join(args.splits, scene_list))
        rows = []
        for scene in scenes:
            for n1 in names:
                n2 = names[rng.randrange(len(names))]
                prop = rng.randint(3, 7) / 10
                rows.append('%s\t%s\t%s\t%.1f' % (scene, n1, n2, prop))
        out = os.path.join(args.splits, '%s_random_test.txt' % kind)
        with open(out, 'w') as f:
            f.write('\n'.join(rows) + '\n')
        print('%s: %d images -> %s' % (kind, len(rows), out))


if __name__ == '__main__':
    main()
