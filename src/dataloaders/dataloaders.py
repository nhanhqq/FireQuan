"""Dataset loading and deterministic train/validation/test partitioning for FireQuan."""
import hashlib
import json
import os

from PIL import Image
from sklearn.model_selection import train_test_split
import torch
from torch.utils.data import DataLoader, Dataset, Subset
from torchvision.datasets import ImageFolder

from .transforms import get_transforms

CONFIG_PATH = 'configs/base/config.json'
with open(CONFIG_PATH, 'r', encoding='utf-8') as f:
    _config_data = json.load(f)

config_paths = _config_data['paths']
config_hyper = _config_data['hyperparameters']

IMG_OK = ('.jpg', '.jpeg', '.png', '.bmp', '.tif', '.tiff', '.webp')
SPLIT_RATIOS = (0.70, 0.10, 0.20)
VAL_FRACTION_FROM_TRAIN = 0.10
SPLIT_SEED = 42

base_dir = config_paths['BASE_DIR']
IMG_SIZE = config_hyper.get('IMG_SIZE', 224)


class CustomImageDataset(Dataset):
    """Lightweight image dataset backed by explicit file paths and labels."""

    def __init__(self, paths, labels, transform=None):
        self.paths = paths
        self.labels = labels
        self.transform = transform

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, idx):
        img_path = self.paths[idx]
        with Image.open(img_path) as img:
            image = img.convert('RGB')
        label = self.labels[idx]
        if self.transform:
            image = self.transform(image)
        return image, torch.tensor(label, dtype=torch.long)


def load_data(batch_size, config):
    """Return disjoint train, validation, and test DataLoaders.

    Supported directory layouts under ``<data_dir>/<dataset>``:
    1. Explicit ``train/``, ``val/``, and ``test/`` class-folder directories.
    2. Official ``train/`` and ``test/`` directories (10% of ``train/`` is
       reserved via stratified sampling with seed 42 for validation; ``test/``
       remains untouched).
    3. Single unsplit class-folder directory (stratified 70%/10%/20% split
       with seed 42).
    """
    root = os.path.join(config.get('data_dir', base_dir), config['name'].lower())
    train_transform, eval_transform = get_transforms(
        is_grayscale=config.get('is_grayscale', False)
    )
    train_root, val_root, test_root = (
        os.path.join(root, split) for split in ('train', 'val', 'test')
    )
    has_train, has_val, has_test = (
        os.path.isdir(path) for path in (train_root, val_root, test_root)
    )
    if has_val and not (has_train and has_test):
        raise ValueError(f"{root}: an explicit validation split requires train and test folders")
    if has_test and not has_train:
        raise ValueError(f"{root}: a test folder requires a train folder")

    source = train_root if has_train else root
    train_set = ImageFolder(source, transform=train_transform)
    n_classes = config.get('n_classes')
    if n_classes is not None and n_classes != len(train_set.classes):
        raise ValueError(f"{root}: configured {n_classes} classes but found {len(train_set.classes)}")
    eval_set = ImageFolder(source, transform=eval_transform)

    if has_train and has_val and has_test:
        val_set = ImageFolder(val_root, transform=eval_transform)
        test_set = ImageFolder(test_root, transform=eval_transform)
    elif has_test:
        test_set = ImageFolder(test_root, transform=eval_transform)
        val_fraction = config.get('val_fraction', VAL_FRACTION_FROM_TRAIN)
        train_idx, val_idx = train_test_split(
            range(len(train_set)),
            test_size=val_fraction,
            random_state=SPLIT_SEED,
            stratify=train_set.targets,
        )
        train_set = Subset(train_set, train_idx)
        val_set = Subset(eval_set, val_idx)
    else:
        held_out_ratio = SPLIT_RATIOS[1] + SPLIT_RATIOS[2]
        train_idx, held_out_idx = train_test_split(
            range(len(train_set)),
            test_size=held_out_ratio,
            random_state=SPLIT_SEED,
            stratify=train_set.targets,
        )
        val_idx, test_idx = train_test_split(
            held_out_idx,
            test_size=SPLIT_RATIOS[2] / held_out_ratio,
            random_state=SPLIT_SEED,
            stratify=[train_set.targets[i] for i in held_out_idx],
        )
        train_set = Subset(train_set, train_idx)
        val_set = Subset(eval_set, val_idx)
        test_set = Subset(eval_set, test_idx)

    for split in (val_set, test_set):
        if isinstance(split, ImageFolder) and split.class_to_idx != eval_set.class_to_idx:
            raise ValueError(f"{split.root}: class folders must match the training split")
    if len(train_set) == 0 or len(val_set) == 0 or len(test_set) == 0:
        raise ValueError(f"{root}: train, validation, and test splits must all be non-empty")
    if len(train_set) < batch_size:
        raise ValueError(f"{root}: training split has fewer than {batch_size} samples")

    loader_options = dict(
        batch_size=batch_size,
        num_workers=config.get('num_workers', min(8, (os.cpu_count() or 1) // 2)),
        pin_memory=torch.cuda.is_available(),
    )
    print(f"{root}: train={len(train_set)}, val={len(val_set)}, test={len(test_set)}")
    return (
        DataLoader(
            train_set,
            shuffle=True,
            drop_last=True,
            generator=torch.Generator().manual_seed(config.get('seed', SPLIT_SEED)),
            **loader_options,
        ),
        DataLoader(val_set, shuffle=False, **loader_options),
        DataLoader(test_set, shuffle=False, **loader_options),
    )


def split_fingerprints(loaders):
    """Fingerprint ordered paths and labels, and reject files shared across splits."""
    records = []
    seen = set()
    for loader in loaders:
        dataset = loader.dataset
        samples = (
            (dataset.dataset.samples[i] for i in dataset.indices)
            if isinstance(dataset, Subset)
            else iter(dataset.samples)
        )
        current = set()
        digest = hashlib.sha256()
        for path, label in samples:
            canonical = os.path.realpath(path)
            identity = os.stat(canonical)
            current.add((identity.st_dev, identity.st_ino))
            digest.update(os.fsencode(canonical))
            digest.update(f"\0{label}\n".encode())
        if current & seen:
            raise ValueError("Train, validation, and test splits share physical files")
        seen.update(current)
        records.append(digest.hexdigest())
    return records
