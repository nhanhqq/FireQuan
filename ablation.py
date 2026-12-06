from main import main

if __name__ == '__main__':
    main(
        default_models=['full', 'no_cnn', 'linear', 'angle', 'fixed_qnn', 'no_entanglement',
                        'compressed_patch', 'fixed_compression', 'raw_patch', 'raw_amplitude'],
        default_datasets=['eurosat', 'plantvillage', 'pcam', 'svhn'],
    )
