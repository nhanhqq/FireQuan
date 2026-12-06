"""Ablation, end-to-end classical dense MLP, and quantum baseline model wrappers."""
import jax
import jax.numpy as jnp
import pennylane as qml

from .observables import readout_features
from .qnn import (
    ALL_OBSERVABLES, CLASSICAL_OUTPUT_DIM, N_QUBITS,
    PatchesEmbedding, cnn_forward, dev, init_params, quantum_circuit,
    scale_features, variational_circuit,
)

DENSE_HIDDEN_WIDTH = 1024
DENSE_DEPTHS = (1, 2, 3, 4)
DENSE_ACTIVATIONS = {
    'relu': jax.nn.relu, 'leaky_relu': jax.nn.leaky_relu,
    'gelu': jax.nn.gelu, 'elu': jax.nn.elu, 'tanh': jnp.tanh,
}
DENSE_MODES = tuple(
    f'dense_{activation}_{depth}'
    for activation in DENSE_ACTIVATIONS
    for depth in DENSE_DEPTHS
)
MODES = (
    'full', 'matched_mlp', 'linear', 'fixed_qnn', 'no_entanglement',
    'angle', 'compressed_patch', 'fixed_compression', 'no_cnn', 'raw_amplitude', 'raw_patch',
    'qcnn', 'qsvm', 'qae', 'qcnn_resnet', 'qsvm_resnet', 'qae_resnet',
) + DENSE_MODES
MLP_INPUTS, MLP_HIDDEN, MLP_OUTPUTS = 16, 6, 84


@qml.qnode(dev, interface='jax', diff_method='parameter-shift')
def controlled_circuit(features, weights, mode):
    if mode == 'angle':
        qml.AngleEmbedding(features, wires=range(N_QUBITS), rotation='X')
    elif mode in ('no_cnn', 'raw_amplitude'):
        qml.AmplitudeEmbedding(features, wires=range(N_QUBITS), pad_with=0., normalize=True)
    else:
        PatchesEmbedding(features, N_QUBITS)
    variational_circuit(weights, entangle=mode != 'no_entanglement')
    return [qml.expval(obs) for obs in ALL_OBSERVABLES]


def count_dense_head_params(depth, n_classes, input_dim=CLASSICAL_OUTPUT_DIM, hidden_width=DENSE_HIDDEN_WIDTH):
    """Return the trainable parameter count of a dense MLP head (excluding Fire512 Head)."""
    widths = [input_dim] + [hidden_width] * int(depth) + [n_classes]
    return sum(n_in * n_out + n_out for n_in, n_out in zip(widths[:-1], widths[1:]))


def prepare_model(key, n_classes, mode, frozen_cnn=None, extract=None):
    """Initialize parameters and forward pass for FireQuan, ablations, and end-to-end dense MLPs.

    By default (``frozen_cnn=None``), ``full``, ``linear``, ``angle``, and all ``DENSE_MODES``
    (1-4 hidden layers of width 1,024) retain ``params['cnn']`` so Fire512 Head and the
    classification head are optimized jointly end to end.
    """
    params = init_params(key, n_classes)
    extra_key = jax.random.fold_in(key, 1)
    fixed_weights = params['q']
    if mode == 'full' and frozen_cnn is None:
        from .qnn import hybrid_model_forward
        return params, hybrid_model_forward
    raw = mode.startswith('raw_') or mode == 'no_cnn'
    dense = mode in DENSE_MODES
    if dense or mode in ('linear', 'matched_mlp', 'fixed_qnn'):
        del params['q']
    if mode == 'linear':
        params['dense_w'] = jax.random.normal(extra_key, (CLASSICAL_OUTPUT_DIM, n_classes)) * 0.1
    if dense:
        activation_name, depth = mode.removeprefix('dense_').rsplit('_', 1)
        activation = DENSE_ACTIVATIONS[activation_name]
        widths = [CLASSICAL_OUTPUT_DIM] + [DENSE_HIDDEN_WIDTH] * int(depth) + [n_classes]
        params['dense'] = [
            (jax.random.normal(layer_key, (n_in, n_out)) / n_in**0.5, jnp.zeros(n_out))
            for layer_key, n_in, n_out in zip(jax.random.split(extra_key, len(widths) - 1),
                                             widths[:-1], widths[1:])
        ]
        del params['dense_w'], params['dense_b']
    if mode == 'matched_mlp':
        k1, k2 = jax.random.split(extra_key)
        params['mlp'] = {
            'w1': jax.random.normal(k1, (MLP_INPUTS, MLP_HIDDEN)) / MLP_INPUTS**0.5,
            'b1': jnp.zeros(MLP_HIDDEN),
            'w2': jax.random.normal(k2, (MLP_HIDDEN, MLP_OUTPUTS)) / MLP_HIDDEN**0.5,
            'b2': jnp.zeros(MLP_OUTPUTS),
        }
        budget = sum(x.size for x in params['mlp'].values())
        if budget != fixed_weights.size:
            raise ValueError(f'MLP has {budget} parameters, QNN has {fixed_weights.size}')
    if mode in ('angle', 'compressed_patch'):
        params['project'] = jax.random.normal(extra_key, (CLASSICAL_OUTPUT_DIM, N_QUBITS)) / CLASSICAL_OUTPUT_DIM**0.5

    family = mode.split('_')[0]
    if family in ('qcnn', 'qsvm', 'qae'):
        from other_architecture.circuits import CIRCUITS, init_params_new
        params = init_params_new(key, n_classes, family.upper())
        baseline_circuit = CIRCUITS[family]
        raw = extract is None
    elif raw or frozen_cnn is not None:
        del params['cnn']

    def forward(p, images):
        if raw:
            size = 13 if mode in ('raw_patch', 'raw_amplitude') else 18
            z = jax.image.resize(images, (len(images), size, size, 3), method='linear', antialias=True)
            z = z.reshape((len(images), -1))
        elif extract is not None:
            z = extract(images)
        else:
            z = cnn_forward(frozen_cnn if frozen_cnn is not None else p['cnn'], images)

        if dense:
            for w, b in p['dense'][:-1]:
                z = activation(z @ w + b)
            w, b = p['dense'][-1]
            return z @ w + b
        if mode == 'matched_mlp':
            m = p['mlp']
            # Fixed signed pooling covers all 512 coordinates. The output uses the
            # same readout shape and parameter budget as the quantum model.
            x = scale_features(z).reshape((len(z), MLP_INPUTS, -1))
            signs = jnp.where(jnp.arange(x.shape[-1]) % 2 == 0, 1, -1)
            x = jnp.mean(x * signs, axis=-1)
            z = jax.nn.gelu(x @ m['w1'] + m['b1']) @ m['w2'] + m['b2']
            z = z[:, jnp.arange(p['dense_w'].shape[0]) % MLP_OUTPUTS]
        elif family in ('qcnn', 'qsvm', 'qae') or mode in ('raw_amplitude', 'no_cnn'):
            z = z.at[:, 0].add(jnp.where(jnp.linalg.norm(z, axis=1) == 0, 1., 0.))
            circuit = baseline_circuit if family in ('qcnn', 'qsvm', 'qae') else (
                lambda x, w: controlled_circuit(x, w, mode)
            )
            z = jax.vmap(lambda x: jnp.asarray(circuit(x, p['q'])))(z)
        elif mode != 'linear':
            weights = p.get('q', fixed_weights)
            if mode in ('angle', 'compressed_patch', 'fixed_compression'):
                if mode == 'fixed_compression':
                    scaled = scale_features(z)
                    z = jnp.stack([
                        jnp.mean(patch, axis=1)
                        for patch in jnp.array_split(scaled, N_QUBITS, axis=1)
                    ], axis=1)
                else:
                    z = jnp.pi * jnp.tanh(z @ p['project'])
                if mode != 'angle':
                    slot = jnp.minimum(jnp.arange(N_QUBITS) * (CLASSICAL_OUTPUT_DIM // N_QUBITS)
                                       + jnp.minimum(jnp.arange(N_QUBITS), CLASSICAL_OUTPUT_DIM % N_QUBITS),
                                       CLASSICAL_OUTPUT_DIM - 1)
                    z = jnp.zeros((len(z), CLASSICAL_OUTPUT_DIM)).at[:, slot].set(z)
            else:
                z = scale_features(z)
                if mode == 'raw_patch':
                    z = jnp.pad(z, ((0, 0), (0, CLASSICAL_OUTPUT_DIM - z.shape[1])))
            circuit = quantum_circuit if mode in ('full', 'fixed_qnn', 'raw_patch') else (
                lambda x, w: controlled_circuit(x, w, mode)
            )
            z = jax.vmap(lambda x: jnp.asarray(circuit(x, weights)))(z)
        return readout_features(z, p['dense_w'].shape[0]) @ p['dense_w'] + p['dense_b']

    return params, forward
