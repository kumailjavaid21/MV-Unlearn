"""Protected-file hashes for v9.1: the whole project except v9_1/, results/v9_1/ and __pycache__."""
import sys
from ..v9 import protect as base

base.OUTPUT = base.ROOT / 'results' / 'v9_1'
base.EXCLUDED_TOP = {'v9_1'}
base.EXCLUDED_RESULTS = {'v9_1'}

if __name__ == '__main__':
    base.main(sys.argv[1])
