"""Fine-tune ImageNet-pretrained ResNet18 backbones on the shared train/val/test splits."""
from main import main


if __name__ == '__main__':
    main(
        default_models=['resnet18_pretrained'],
        default_datasets=['eurosat', 'pcam', 'plantvillage', 'svhn'],
    )
