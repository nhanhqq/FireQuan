import hashlib
import os
import torch
from torch.utils.data import Dataset, DataLoader, Subset
from torchvision.datasets import ImageFolder
from PIL import Image
from sklearn.model_selection import train_test_split
from .transforms import get_transforms
import json
config_path = 'configs/base/config.json'
with open(config_path, 'r') as f:
    config_paths = json.load(f)['paths']
IMG_OK = ('.jpg','.jpeg','.png','.bmp','.tif','.tiff','.webp')
SPLIT_RATIOS = (0.70, 0.10, 0.20)
SPLIT_TOLERANCE = 0.005
base_dir = config_paths['BASE_DIR']
base_dir2 = config_paths.get('BASE_DIR2', './data2')
base_dir3 = config_paths.get('BASE_DIR3', './data3')
IMG_SIZE = config_paths.get('IMG_SIZE', 224)
def first_exist(*paths):
    for p in paths:
        if p and os.path.exists(p):
            return p
    return None

def validate_split_sizes(sizes, root):
    total = sum(sizes)
    if total == 0:
        raise ValueError(f"{root}: the supplied data splits are empty")
    observed = tuple(size / total for size in sizes)
    if any(abs(actual - expected) > SPLIT_TOLERANCE
           for actual, expected in zip(observed, SPLIT_RATIOS)):
        formatted = ", ".join(f"{value:.3f}" for value in observed)
        raise ValueError(
            f"{root}: expected train/validation/test proportions of 0.70/0.10/0.20 "
            f"(tolerance {SPLIT_TOLERANCE:.3f}); found {formatted}."
        )

class CustomImageDataset(Dataset):
    def __init__(self, paths, labels, transform=None):
        self.paths = paths
        self.labels = labels
        self.transform = transform
    def __len__(self):
        return len(self.paths)
    def __getitem__(self, idx):
        img_path = self.paths[idx]
        try:
            image = Image.open(img_path).convert('RGB')
        except Exception as e:
            print(f"Warning: Error loading image {img_path}, returning placeholder. Error: {e}")
            image = Image.new('RGB', (IMG_SIZE, IMG_SIZE), color='pink')
        label = self.labels[idx]
        if self.transform:
            image = self.transform(image)
        return image, torch.tensor(label, dtype=torch.long)
def load_data(batch_size, config):
    """Return train, validation, and test loaders with distinct samples."""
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
    n_classes = config.get("n_classes")
    if n_classes is not None and n_classes != len(train_set.classes):
        raise ValueError(f"{root}: configured {n_classes} classes but found {len(train_set.classes)}")
    eval_set = ImageFolder(source, transform=eval_transform)
    if has_train and has_val and has_test:
        val_set = ImageFolder(val_root, transform=eval_transform)
        test_set = ImageFolder(test_root, transform=eval_transform)
    elif has_test:
        test_set = ImageFolder(test_root, transform=eval_transform)
        total_size = len(train_set) + len(test_set)
        observed_test_ratio = len(test_set) / total_size
        if abs(observed_test_ratio - SPLIT_RATIOS[2]) > SPLIT_TOLERANCE:
            raise ValueError(
                f"{root}: a train/test-only layout can be completed to 70/10/20 only "
                f"when test already contains 20% of all samples; found {observed_test_ratio:.3f}. "
                "Provide explicit train/val/test folders instead."
            )
        validation_size = round(total_size * SPLIT_RATIOS[1])
        train_idx, val_idx = train_test_split(
            range(len(train_set)), test_size=validation_size, random_state=42,
            stratify=train_set.targets,
        )
        train_set = Subset(train_set, train_idx)
        val_set = Subset(eval_set, val_idx)
    else:
        train_idx, held_out_idx = train_test_split(
            range(len(train_set)), test_size=SPLIT_RATIOS[1] + SPLIT_RATIOS[2], random_state=42,
            stratify=train_set.targets,
        )
        val_idx, test_idx = train_test_split(
            held_out_idx, test_size=SPLIT_RATIOS[2] / (SPLIT_RATIOS[1] + SPLIT_RATIOS[2]), random_state=42,
            stratify=[train_set.targets[i] for i in held_out_idx],
        )
        train_set = Subset(train_set, train_idx)
        val_set = Subset(eval_set, val_idx)
        test_set = Subset(eval_set, test_idx)

    for split in (val_set, test_set):
        if isinstance(split, ImageFolder) and split.class_to_idx != eval_set.class_to_idx:
            raise ValueError(f"{split.root}: class folders must match the training split")
    validate_split_sizes((len(train_set), len(val_set), len(test_set)), root)
    if len(train_set) < batch_size:
        raise ValueError(f"{root}: training split has fewer than {batch_size} samples")

    loader_options = dict(
        batch_size=batch_size, num_workers=config.get("num_workers", min(8, (os.cpu_count() or 1) // 2)),
        pin_memory=torch.cuda.is_available(),
    )
    print(f"{root}: train={len(train_set)}, val={len(val_set)}, test={len(test_set)}")
    return (
        DataLoader(train_set, shuffle=True, drop_last=True,
                   generator=torch.Generator().manual_seed(config.get("seed", 42)),
                   **loader_options),
        DataLoader(val_set, shuffle=False, **loader_options),
        DataLoader(test_set, shuffle=False, **loader_options),
    )

def split_fingerprints(loaders):
    """Fingerprint ordered paths and labels, and reject files shared across splits."""
    records = []
    seen = set()
    for loader in loaders:
        dataset = loader.dataset
        samples = (dataset.dataset.samples[i] for i in dataset.indices) if isinstance(
            dataset, Subset) else iter(dataset.samples)
        current = set()
        digest = hashlib.sha256()
        for path, label in samples:
            canonical = os.path.realpath(path)
            identity = os.stat(canonical)
            current.add((identity.st_dev, identity.st_ino))
            digest.update(os.fsencode(canonical))
            digest.update(f"\0{label}\n".encode())
        if current & seen:
            raise ValueError("Train, validation and test share physical files")
        seen.update(current)
        records.append(digest.hexdigest())
    return records
