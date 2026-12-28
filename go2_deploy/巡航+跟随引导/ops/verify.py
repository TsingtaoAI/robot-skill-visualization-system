"""Run the offline application suite AND the retained historical checks by default."""
import argparse
import os
from pathlib import Path
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

def verify(group):
    loader = unittest.TestLoader()
    loader.testMethodPrefix = 'historical_' if group == 'historical' else 'test'
    suite = loader.discover(str(ROOT), pattern='test*.py')
    count = suite.countTestCases()
    print(f'\n== {group}: {count} offline checks ==', file=sys.stderr, flush=True)
    if not count:
        raise RuntimeError(f'Empty suite: {group}')
    result = unittest.TextTestRunner(verbosity=1).run(suite)
    return result.wasSuccessful()

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--suite', default='all', choices=('current','historical','all'))
    args = parser.parse_args()
    os.chdir(ROOT)
    groups = ('current', 'historical') if args.suite == 'all' else (args.suite,)
    results = [verify(group) for group in groups]
    raise SystemExit(0 if all(results) else 1)
