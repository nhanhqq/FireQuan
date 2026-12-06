"""Run architectural ablations (Table 13) and end-to-end dense MLP comparisons (Table 14)."""
from main import main
from src.models.controls import DENSE_MODES

if __name__ == '__main__':
    main(
        default_models=['full', 'no_cnn', 'linear', 'angle', *DENSE_MODES,
                        'fixed_qnn', 'no_entanglement',
                        'compressed_patch', 'fixed_compression', 'raw_patch', 'raw_amplitude'],
        default_datasets=['eurosat', 'pcam', 'plantvillage', 'svhn'],
    )
