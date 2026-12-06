"""Shared train/validation/test data loading helper for ablation studies."""
from torch.utils.data import Subset

from src.dataloaders.dataloaders import load_data


def load_ablation_data(batch_size, config):
    """Load disjoint train, validation, and test loaders using the shared protocol."""
    train_loader, val_loader, test_loader = load_data(batch_size, config)
    dataset = train_loader.dataset
    base_dataset = dataset.dataset if isinstance(dataset, Subset) else dataset
    n_classes = len(base_dataset.classes)
    return train_loader, val_loader, test_loader, n_classes
