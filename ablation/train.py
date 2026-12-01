"""Compatibility entry point for the shared training protocol."""
from src.engines.train import train_model as train_shared

LEGACY_MODES = {'no_quantum': 'linear', 'no_patch_embed': 'angle'}


def train_model(key, config):
    mode = config.get('ablation_mode', 'full')
    return train_shared(key, dict(config, model=LEGACY_MODES.get(mode, mode)))
