"""CNN and ViT training on the same splits as FireQuan."""
import copy
import json
import math
from pathlib import Path

from sklearn.metrics import accuracy_score, f1_score, recall_score
import torch
from torchvision import models

from src.dataloaders.dataloaders import load_data, split_fingerprints
from src.engines.train import EVAL_EVERY_N_EPOCHS, LEARNING_RATE, MIN_LEARNING_RATE, WARMUP_EPOCHS

CNN = {
    'squeezenet': 'squeezenet1_1', 'shufflenet': 'shufflenet_v2_x1_0',
    'efficientnet': 'efficientnet_b0', 'mobilenet': 'mobilenet_v3_large',
    'resnet18': 'resnet18', 'resnet50': 'resnet50',
    'vit_b_32': 'vit_b_32', 'swin_v2_t': 'swin_v2_t', 'maxvit_t': 'maxvit_t',
}
TORCH_MODELS = tuple(CNN) + ('resnet18_pretrained',)


def train_torch(config):
    name = config['model']
    train, val, test = load_data(config['batch_size'], config)
    splits = split_fingerprints((train, val, test))
    out = Path(config['output']) / config['name'] / str(config['seed'])
    out.mkdir(parents=True, exist_ok=True)
    result_path = out / f'{name}.json'
    result_path.unlink(missing_ok=True)
    classes = config['n_classes']
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    if name == 'resnet18_pretrained':
        model = models.resnet18(weights=models.ResNet18_Weights.DEFAULT)
        model.fc = torch.nn.Linear(model.fc.in_features, classes)
    else:
        model = models.get_model(CNN[name], weights=None, num_classes=classes)
    model.to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)
    epochs = config['n_epochs']
    warmup = min(WARMUP_EPOCHS, epochs - 1) * len(train)
    total = epochs * len(train)

    def evaluate(loader):
        model.eval()
        true, pred = [], []
        loss_sum = 0.
        with torch.inference_mode():
            for images, labels in loader:
                logits = model(images.to(device))
                loss_sum += torch.nn.functional.cross_entropy(
                    logits, labels.to(device), reduction='sum').item()
                pred.extend(logits.argmax(1).cpu().tolist())
                true.extend(labels.tolist())
        return dict(loss=loss_sum / len(true), accuracy=accuracy_score(true, pred),
                    recall=recall_score(true, pred, average='macro', zero_division=0),
                    f1=f1_score(true, pred, average='macro', zero_division=0))

    best, misses, step = -math.inf, 0, 0
    best_epoch = None
    for epoch in range(1, epochs + 1):
        model.train()
        for images, labels in train:
            if step < warmup:
                lr = LEARNING_RATE * step / warmup
            else:
                lr = MIN_LEARNING_RATE + (LEARNING_RATE - MIN_LEARNING_RATE) * (
                    1 + math.cos(math.pi * (step - warmup) / (total - warmup))) / 2
            optimizer.param_groups[0]['lr'] = lr
            optimizer.zero_grad()
            loss = torch.nn.functional.cross_entropy(model(images.to(device)), labels.to(device))
            loss.backward()
            optimizer.step()
            step += 1
        if epoch % EVAL_EVERY_N_EPOCHS and epoch != epochs:
            continue
        score = evaluate(val)['accuracy']
        print(f"{config['name']} | {name} | epoch {epoch} | validation accuracy {score:.6f}")
        if score > best:
            best, misses = score, 0
            best_epoch = epoch
            checkpoint = copy.deepcopy({key: value.detach().cpu() for key, value in model.state_dict().items()})
        else:
            misses += 1
            if misses == 5:
                break
    model.load_state_dict(checkpoint)
    torch.save(checkpoint, out / f'{name}.pt')
    result = evaluate(test)
    result_path.write_text(json.dumps({
        'dataset': config['name'], 'model': name, 'seed': config['seed'],
        'trainable_parameters': sum(p.numel() for p in model.parameters() if p.requires_grad),
        'best_val_accuracy': best, 'best_val_epoch': best_epoch, 'test': result,
        'split_sha256': splits,
        'sizes': [len(loader.dataset) for loader in (train, val, test)],
    }, indent=2) + '\n')
    print(f'{name} final test {result}')


def resnet_features(checkpoint, classes):
    import jax
    import jax.numpy as jnp
    import numpy as np

    model = models.resnet18(weights=None, num_classes=classes)
    model.load_state_dict(torch.load(checkpoint, map_location='cpu', weights_only=True))
    model.fc = torch.nn.Identity()
    model.eval()

    def extract(images):
        with torch.inference_mode():
            x = torch.from_numpy(np.array(images)).permute(0, 3, 1, 2)
            return model(x).numpy()

    def features(images):
        return jax.pure_callback(extract, jax.ShapeDtypeStruct((len(images), 512), jnp.float32), images)

    return features
