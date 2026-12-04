"""Summary statistics (mean / std / quartiles) of per-image angular errors.

    python tools/eval_stats.py outputs/beyondrgb/test/beyondrgb_results.csv

For BeyondRGB results the Lab ('clb_*') and Field ('outdoor_*') subsets are reported separately.
"""
import argparse
import os
import sys

import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from iss.data import subset_of  # noqa: E402
from iss.utils import ae_statistics, format_stats  # noqa: E402


def main():
    p = argparse.ArgumentParser()
    p.add_argument('csv', nargs='+', help='result CSV(s) written by tools/test.py (columns: name, AE)')
    args = p.parse_args()
    for path in args.csv:
        df = pd.read_csv(path)
        print(path)
        print(format_stats('all', ae_statistics(df['AE'])))
        subsets = df['name'].map(subset_of)
        for s in ('Lab', 'Field'):
            if (subsets == s).any():
                print(format_stats(s, ae_statistics(df.loc[subsets == s, 'AE'])))


if __name__ == '__main__':
    main()
