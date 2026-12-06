"""Train and compare models on shared train, validation and test splits."""
import argparse
import json
from pathlib import Path
import random

import jax
import numpy as np
import torch

from src.engines.train import train_model
from src.engines.torch_baselines import TORCH_MODELS, train_torch
from src.models.controls import DENSE_MODES, MODES


def main(default_models=None, default_datasets=None):
    config = json.loads(Path('configs/base/config.json').read_text())
    runs = {item['name']: item for item in config['runs']}
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--datasets', nargs='+', choices=list(runs), default=default_datasets or list(runs))
    parser.add_argument('--models', nargs='+', choices=(*MODES, *TORCH_MODELS), default=default_models or ['full'])
    default_seeds = config['hyperparameters'].get('SEEDS', [config['hyperparameters']['SEED']])
    parser.add_argument('--seeds', nargs='+', type=int, default=default_seeds)
    parser.add_argument('--epochs', type=int)
    parser.add_argument('--batch-size', type=int, default=config['hyperparameters']['BATCH_SIZE'])
    parser.add_argument('--data-dir', type=Path, default=Path(config['paths']['BASE_DIR']))
    parser.add_argument('--output', type=Path, default=Path('output/review'))
    parser.add_argument('--num-workers', type=int, default=4)
    parser.add_argument(
        '--frozen',
        action='store_true',
        help='Optional diagnostic flag: freeze Fire512 Head from linear.msgpack '
             '(disabled by default; FireQuan and dense MLP heads train end to end)',
    )
    args = parser.parse_args()
    if args.frozen and set(args.models) - {'full', 'matched_mlp', *DENSE_MODES}:
        parser.error('--frozen supports full, matched_mlp and dense controls')
    if args.epochs is not None and args.epochs < 1:
        parser.error('--epochs must be positive')
    if args.batch_size < 1 or args.num_workers < 0:
        parser.error('--batch-size must be positive and --num-workers must be non-negative')
    print(f'JAX devices: {jax.devices()}')

    for dataset in args.datasets:
        cfg = runs[dataset].copy()
        root = args.data_dir / dataset
        if not root.is_dir():
            parser.error(f'dataset directory missing: {root}')
        train_root = root / 'train' if (root / 'train').is_dir() else root
        cfg['n_classes'] = cfg.get('n_classes') or len([
            path for path in train_root.iterdir() if path.is_dir() and not path.name.startswith('.')
        ])
        cfg.update(batch_size=args.batch_size, data_dir=args.data_dir, output=args.output,
                   num_workers=args.num_workers, n_epochs=args.epochs or cfg['n_epochs'])
        for seed in args.seeds:
            for model in args.models:
                random.seed(seed)
                np.random.seed(seed)
                torch.manual_seed(seed)
                backbone_dir = args.output / dataset / str(seed)
                run = dict(cfg, seed=seed, model=model)
                if args.frozen:
                    run['frozen_backbone'] = backbone_dir / 'linear.msgpack'
                if model.endswith('_resnet'):
                    run['resnet_checkpoint'] = backbone_dir / 'resnet18_pretrained.pt'
                if model in TORCH_MODELS:
                    train_torch(run)
                else:
                    train_model(jax.random.PRNGKey(seed), run)


if __name__ == '__main__':
    main()
