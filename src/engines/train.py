import jax
import jax.numpy as jnp
import optax
import json
from pathlib import Path
import numpy as np
from tqdm.auto import tqdm
from flax import serialization
from src.models.controls import prepare_model
from src.dataloaders.dataloaders import load_data, split_fingerprints
from src.engines.eval import make_evaluator
config_path = 'configs/base/config.json'
with open(config_path, 'r') as f:
    config_hyper = json.load(f)['hyperparameters']
BATCH_SIZE = config_hyper['BATCH_SIZE']
LEARNING_RATE = config_hyper['LEARNING_RATE']
EVAL_EVERY_N_EPOCHS = config_hyper['EVAL_EVERY_N_EPOCHS']
WARMUP_EPOCHS = config_hyper['WARMUP_EPOCHS']
MIN_LEARNING_RATE = config_hyper['MIN_LEARNING_RATE']
def train_model(key, config):
    params_key, _ = jax.random.split(key)
    n_epochs = config['n_epochs']
    n_classes = config['n_classes']
    dataset_name = config['name']
    batch_size = config.get('batch_size', BATCH_SIZE)
    train_loader, val_loader, test_loader = load_data(batch_size, config)
    splits = split_fingerprints((train_loader, val_loader, test_loader))
    mode = config.get('model', 'full')
    seed = config.get('seed', 42)
    out = Path(config.get('output', 'output/review')) / dataset_name / str(seed)
    out.mkdir(parents=True, exist_ok=True)
    frozen_path = config.get('frozen_backbone')
    frozen_cnn = None
    if frozen_path:
        validate_reference(frozen_path, splits)
        frozen_cnn = serialization.msgpack_restore(Path(frozen_path).read_bytes())['cnn']
    extract = None
    if mode.endswith('_resnet'):
        validate_reference(config['resnet_checkpoint'], splits)
        from src.engines.torch_baselines import resnet_features
        extract = resnet_features(config['resnet_checkpoint'], n_classes)
    params, forward = prepare_model(params_key, n_classes, mode, frozen_cnn, extract)
    evaluate_model = make_evaluator(forward)
    parameter_count = sum(p.size for p in jax.tree_util.tree_leaves(params))
    head_parameter_count = sum(
        p.size for name, tree in params.items() if name != 'cnn'
        for p in jax.tree_util.tree_leaves(tree)
    )
    print(
        f"{dataset_name} | {mode} | seed {seed} | "
        f"{parameter_count:,} trainable parameters ({head_parameter_count:,} head)"
    )

    def cost_func(params, images, labels):
        logits = forward(params, images)
        loss = jnp.mean(optax.softmax_cross_entropy_with_integer_labels(logits, labels))
        return loss, logits

    steps = len(train_loader)
    warmup_steps = min(WARMUP_EPOCHS, n_epochs - 1) * steps
    lr_schedule = optax.warmup_cosine_decay_schedule(
        init_value=0.0, peak_value=LEARNING_RATE, warmup_steps=warmup_steps,
        decay_steps=n_epochs * steps, end_value=MIN_LEARNING_RATE)
    optimizer = optax.adam(learning_rate=lr_schedule)
    opt_state = optimizer.init(params)
    @jax.jit
    def train_step(params, opt_state, images, labels):
        (loss, logits), grads = jax.value_and_grad(cost_func, has_aux=True)(params, images, labels)
        updates, opt_state = optimizer.update(grads, opt_state, params)
        new_params = optax.apply_updates(params, updates)
        return new_params, opt_state, loss, logits
    history = {'train_cost': [], 'train_acc': [], 'val_cost': [], 'val_acc': [], 'val_recall': [], 'val_f1': []}
    run_name = f"{mode}_frozen" if frozen_path else mode
    results_filename = out / f'{run_name}.txt'
    result_path = out / f'{run_name}.json'
    result_path.unlink(missing_ok=True)
    results_filename.write_text('')
    checkpoint_path = out / f'{run_name}.msgpack'
    best_val_acc = -float("inf")
    best_params = None
    epochs_no_improve = 0
    patience = 5
    for epoch in range(n_epochs):
        epoch_train_loss = 0.0
        num_batches = 0
        all_train_labels, all_train_preds = [], []
        pbar = tqdm(train_loader, desc=f"Epoch {epoch+1}/{n_epochs} Training ({dataset_name})")
        for batch_x_torch, batch_y_torch in pbar:
            batch_x = jnp.asarray(batch_x_torch.permute(0, 2, 3, 1).numpy())
            batch_y = jnp.asarray(batch_y_torch.numpy())
            params, opt_state, batch_loss, batch_logits = train_step(params, opt_state, batch_x, batch_y)
            epoch_train_loss += batch_loss.item()
            num_batches += 1
            batch_preds = jnp.argmax(batch_logits, axis=1)
            all_train_labels.append(np.array(batch_y))
            all_train_preds.append(np.array(batch_preds))
            pbar.set_postfix({'batch_loss': f'{batch_loss.item():.4f}'})
        if num_batches == 0:
            print(f"Epoch {epoch+1} had no data. Stopping training for {dataset_name}.")
            break
        avg_epoch_loss = epoch_train_loss / num_batches
        all_train_labels_np = np.concatenate(all_train_labels)
        all_train_preds_np = np.concatenate(all_train_preds)
        epoch_train_acc = np.mean(all_train_labels_np == all_train_preds_np)
        history['train_cost'].append(avg_epoch_loss)
        history['train_acc'].append(epoch_train_acc)
        if (epoch + 1) % EVAL_EVERY_N_EPOCHS == 0 or (epoch + 1) == n_epochs:
            print(f"\n--- Validating {dataset_name} at Epoch {epoch+1} ---")
            val_cost, val_acc, val_recall, val_f1 = evaluate_model(params, val_loader)
            history['val_cost'].append(val_cost)
            history['val_acc'].append(val_acc)
            history['val_recall'].append(val_recall)
            history['val_f1'].append(val_f1)
            if val_acc > best_val_acc:
                best_val_acc = val_acc
                epochs_no_improve = 0
                best_params = params
                bytes_output = serialization.to_bytes(best_params)
                with open(checkpoint_path, 'wb') as f:
                    f.write(bytes_output)
                print(f"** New best model found! Val Acc: {best_val_acc:.4f}. Checkpoint saved to {checkpoint_path} **")
            else:
                epochs_no_improve += 1
            with open(results_filename, 'a') as f:
                log_entry = (f"epoch: {epoch+1} "
                             f"train_cost: {avg_epoch_loss:.4f} train_acc: {epoch_train_acc:.4f} "
                             f"val_cost: {val_cost:.4f} val_acc: {val_acc:.4f} "
                             f"val_recall: {val_recall:.4f} val_f1: {val_f1:.4f}\n")
                f.write(log_entry)
            print(f"Epoch {epoch+1} Results: Train Loss: {avg_epoch_loss:.4f}, Train Acc: {epoch_train_acc:.4f}, Val Acc: {val_acc:.4f}, Val F1: {val_f1:.4f}")
            if epochs_no_improve >= patience:
                print(f"\nEarly stopping triggered after {patience} evaluation steps ({patience * EVAL_EVERY_N_EPOCHS} epochs) with no improvement.")
                break
        else:
            with open(results_filename, 'a') as f:
                f.write(f"Train Loss: {avg_epoch_loss:.4f}, Train Acc: {epoch_train_acc:.4f}\n")
            print(f"Epoch {epoch+1} finished. Train Loss: {avg_epoch_loss:.4f}, Train Acc: {epoch_train_acc:.4f}")
    print(f"\nMetrics for {dataset_name} saved to: {results_filename}")
    print(f"Best validation accuracy for {dataset_name}: {best_val_acc:.4f}")
    if best_params is None:
        raise RuntimeError(f"No validation checkpoint selected for {dataset_name}")
    test_cost, test_acc, test_recall, test_f1 = evaluate_model(best_params, test_loader)
    history['test'] = dict(loss=test_cost, accuracy=test_acc, recall=test_recall, f1=test_f1)
    test_summary = (
        f"final_test cost: {test_cost:.6f} acc: {test_acc:.6f} "
        f"macro_recall: {test_recall:.6f} macro_f1: {test_f1:.6f}"
    )
    with open(results_filename, 'a') as f:
        f.write(test_summary + '\n')
    print(test_summary)
    result_path.write_text(json.dumps({
        'dataset': dataset_name, 'model': run_name, 'seed': seed,
        'trainable_parameters': int(parameter_count),
        'head_parameters': int(head_parameter_count),
        'end_to_end_backbone': bool('cnn' in params),
        'best_val_accuracy': float(best_val_acc),
        'split_sha256': splits,
        'backbone_checkpoint': str(frozen_path or config.get('resnet_checkpoint') or ''),
        'sizes': [len(loader.dataset) for loader in (train_loader, val_loader, test_loader)],
        'test': {metric: float(value) for metric, value in history['test'].items()},
    }, indent=2) + '\n')
    return history


def validate_reference(path, splits):
    reference = json.loads(Path(path).with_suffix('.json').read_text())
    if reference['split_sha256'] != splits:
        raise ValueError(f"Backbone checkpoint uses different split manifests: {path}")
