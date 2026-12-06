"""Ablation model definitions reusing the shared Fire512 Head and QNN components."""
import jax
import jax.numpy as jnp
import optax
import pennylane as qml

from src.models.controls import DENSE_ACTIVATIONS, DENSE_MODES, prepare_model
from src.models.fire512head import Fire, Fire512, cnn_forward
from src.models.observables import ALL_OBSERVABLES, N_QUANTUM_FEATURES, N_QUBITS, readout_features
from src.models.qnn import (
    CLASSICAL_OUTPUT_DIM,
    IMG_SIZE,
    K_LAYERS,
    PatchesEmbedding,
    conv10,
    count_total_params,
    dev,
    scale_features,
    variational_circuit,
)


@qml.qnode(dev, interface='jax', diff_method='parameter-shift')
def quantum_circuit_full(inputs, q_weights):
    PatchesEmbedding(inputs, N_QUBITS)
    variational_circuit(q_weights)
    return [qml.expval(obs) for obs in ALL_OBSERVABLES]


@qml.qnode(dev, interface='jax', diff_method='parameter-shift')
def quantum_circuit_amplitude(inputs, q_weights):
    qml.AmplitudeEmbedding(features=inputs, wires=range(N_QUBITS), pad_with=0.0, normalize=True)
    variational_circuit(q_weights)
    return [qml.expval(obs) for obs in ALL_OBSERVABLES]


@qml.qnode(dev, interface='jax', diff_method='parameter-shift')
def quantum_circuit_angle(inputs, q_weights):
    qml.AngleEmbedding(features=inputs, wires=range(N_QUBITS), rotation='X')
    variational_circuit(q_weights)
    return [qml.expval(obs) for obs in ALL_OBSERVABLES]


def init_params(key, n_classes, ablation_mode):
    if ablation_mode in DENSE_MODES:
        params, _ = prepare_model(key, n_classes, ablation_mode)
        return params
    cnn_key, q_key, dw_key, db_key, proj_w_key, proj_b_key = jax.random.split(key, 6)
    cnn_model = Fire512()
    dummy_input = jnp.ones((1, IMG_SIZE, IMG_SIZE, 3))
    cnn_params = cnn_model.init(cnn_key, dummy_input)['params']
    num_q_weights = count_total_params(N_QUBITS, K_LAYERS)
    q_weights = jax.random.normal(q_key, shape=(num_q_weights,)) * 0.01
    feature_dim = CLASSICAL_OUTPUT_DIM if ablation_mode == 'no_quantum' else N_QUANTUM_FEATURES
    dense_w = jax.random.normal(dw_key, shape=(feature_dim, n_classes)) * 0.1
    dense_b = jax.random.normal(db_key, shape=(n_classes,)) * 0.1
    proj_w = jax.random.normal(proj_w_key, shape=(CLASSICAL_OUTPUT_DIM, N_QUBITS)) * 0.1
    proj_b = jax.random.normal(proj_b_key, shape=(N_QUBITS,)) * 0.1
    return {
        'cnn': cnn_params,
        'q': q_weights,
        'dense_w': dense_w,
        'dense_b': dense_b,
        'proj_w': proj_w,
        'proj_b': proj_b,
    }


def hybrid_model_forward(params, image_batch, ablation_mode):
    if ablation_mode == 'no_cnn':
        resized = jax.image.resize(
            image_batch, (image_batch.shape[0], 18, 18, 3), method='linear', antialias=True
        )
        flat_images = resized.reshape(image_batch.shape[0], -1)
        flat_images = flat_images.at[:, 0].add(
            jnp.where(jnp.linalg.norm(flat_images, axis=1) == 0, 1.0, 0.0)
        )
        q_out = jax.vmap(lambda vec: jnp.asarray(quantum_circuit_amplitude(vec, params['q'])))(
            flat_images
        )
        return readout_features(q_out, params['dense_w'].shape[0], N_QUBITS) @ params['dense_w'] + params['dense_b']

    fire_features = cnn_forward(params['cnn'], image_batch)
    if ablation_mode in DENSE_MODES:
        activation_name, _ = ablation_mode.removeprefix('dense_').rsplit('_', 1)
        activation = DENSE_ACTIVATIONS[activation_name]
        z = fire_features
        for w, b in params['dense'][:-1]:
            z = activation(z @ w + b)
        w, b = params['dense'][-1]
        return z @ w + b

    if ablation_mode == 'no_quantum':
        return fire_features @ params['dense_w'] + params['dense_b']

    if ablation_mode == 'no_patch_embed':
        projected_features = jnp.pi * jnp.tanh(fire_features @ params['proj_w'] + params['proj_b'])
        q_out = jax.vmap(lambda vec: jnp.asarray(quantum_circuit_angle(vec, params['q'])))(
            projected_features
        )
        return readout_features(q_out, params['dense_w'].shape[0], N_QUBITS) @ params['dense_w'] + params['dense_b']

    scaled_features = scale_features(fire_features)
    q_out = jax.vmap(lambda vec: jnp.asarray(quantum_circuit_full(vec, params['q'])))(
        scaled_features
    )
    return readout_features(q_out, params['dense_w'].shape[0], N_QUBITS) @ params['dense_w'] + params['dense_b']


def cost_func(params, images, labels, ablation_mode):
    logits = hybrid_model_forward(params, images, ablation_mode)
    loss = optax.softmax_cross_entropy_with_integer_labels(logits, labels)
    return jnp.mean(loss), logits
