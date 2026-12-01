"""Run the existing quantum baseline circuits on the common image splits."""
from pathlib import Path
import sys

if __package__ in (None, ''):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from main import main

if __name__ == '__main__':
    main(default_models=['qcnn', 'qsvm', 'qae'], default_datasets=['eurosat', 'svhn', 'plantvillage', 'pcam'])
