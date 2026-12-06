"""Extract frozen ResNet18 features on the shared train, validation, and test splits."""
import argparse
import json
from pathlib import Path
import sys

if __package__ in (None, ''):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch
import torch.nn as nn
from torchvision import models
from tqdm.auto import tqdm

from src.dataloaders.dataloaders import load_data, split_fingerprints


def load_resnet18_extractor(n_classes, checkpoint=None, device=None):
    device = device or torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    if checkpoint is not None:
        model = models.resnet18(weights=None, num_classes=n_classes)
        model.load_state_dict(torch.load(checkpoint, map_location=device, weights_only=True))
    else:
        model = models.resnet18(weights=models.ResNet18_Weights.DEFAULT)
    model.fc = nn.Identity()
    model.to(device)
    model.eval()
    return model


def extract_split(model, loader, device, desc):
    features, labels = [], []
    with torch.inference_mode():
        for images, targets in tqdm(loader, desc=desc, leave=False):
            features.append(model(images.to(device)).cpu())
            labels.append(targets)
    return {'features': torch.cat(features), 'labels': torch.cat(labels)}


def main():
    config = json.loads(Path('configs/base/config.json').read_text(encoding='utf-8'))
    runs = {item['name']: item for item in config['runs']}
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--datasets', nargs='+', choices=list(runs), default=['eurosat', 'pcam', 'plantvillage', 'svhn'])
    parser.add_argument('--data-dir', type=Path, default=Path(config['paths']['BASE_DIR']))
    parser.add_argument('--checkpoint', type=Path, help='Optional fine-tuned ResNet18 checkpoint (.pt)')
    parser.add_argument('--output-dir', type=Path, default=Path('output/resnet18_features'))
    parser.add_argument('--batch-size', type=int, default=config['hyperparameters']['BATCH_SIZE'])
    parser.add_argument('--num-workers', type=int, default=4)
    args = parser.parse_args()

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    for dataset_name in args.datasets:
        cfg = dict(
            runs[dataset_name],
            data_dir=args.data_dir,
            num_workers=args.num_workers,
        )
        train_loader, val_loader, test_loader = load_data(args.batch_size, cfg)
        splits = split_fingerprints((train_loader, val_loader, test_loader))
        base_ds = getattr(train_loader.dataset, 'dataset', train_loader.dataset)
        n_classes = len(base_ds.classes)
        model = load_resnet18_extractor(n_classes, args.checkpoint, device)

        out_dir = args.output_dir / dataset_name
        out_dir.mkdir(parents=True, exist_ok=True)
        for split_name, loader in (('train', train_loader), ('val', val_loader), ('test', test_loader)):
            payload = extract_split(model, loader, device, f'{dataset_name} ({split_name})')
            torch.save(payload, out_dir / f'{split_name}.pt')
        (out_dir / 'split_metadata.json').write_text(
            json.dumps({'dataset': dataset_name, 'split_sha256': splits}, indent=2) + '\n',
            encoding='utf-8',
        )


if __name__ == '__main__':
    main()
