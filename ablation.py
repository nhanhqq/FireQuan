from main import main

if __name__ == '__main__':
    main(
        default_models=['full', 'linear', 'fixed_qnn', 'no_entanglement',
                        'angle', 'compressed_patch', 'fixed_compression', 'raw_patch', 'raw_amplitude'],
        default_datasets=['eurosat', 'plantvillage', 'pcam', 'svhn'],
    )
