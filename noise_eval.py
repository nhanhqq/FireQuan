"""Evaluate a frozen FireQuan checkpoint under specified depolarization rates."""
import argparse
from contextlib import redirect_stdout
import json
from pathlib import Path
import sys

from flax import serialization
import jax.numpy as jnp
from src.models.observables import readout_features

import numpy as np
from qiskit.quantum_info import DensityMatrix, Pauli, Statevector, SuperOp
from sklearn.metrics import accuracy_score, f1_score

from hardware import export_circuit
from src.dataloaders.dataloaders import load_data, split_fingerprints
from src.engines.train import validate_reference
from src.models.qnn import cnn_forward, scale_features


def depolarizing_channel(rate, wires):
    dim = 2**wires
    identity_vector = np.eye(dim).reshape(-1)
    replacement = np.outer(identity_vector, identity_vector) / dim
    return SuperOp((1 - rate) * np.eye(dim**2) + rate * replacement)


def noisy_readout(unitary, observables, rate):
    if rate:
        channels = {1: depolarizing_channel(rate, 1),
                    2: depolarizing_channel(10 * rate, 2)}
        state = DensityMatrix.from_label('0' * unitary.num_qubits)
        for instruction in unitary.data:
            wires = [unitary.find_bit(qubit).index for qubit in instruction.qubits]
            state = state.evolve(instruction.operation, qargs=wires)
            state = state.evolve(channels[len(wires)], qargs=wires)
    else:
        state = Statevector.from_instruction(unitary)
    expectations = []
    for obs in observables:
        factors = [factor.name[-1] for factor in getattr(obs, 'operands', (obs,))]
        value = state.expectation_value(Pauli(''.join(reversed(factors))), qargs=list(obs.wires))
        expectations.append(value.real * (1 - .02 * rate)**len(factors))
    return np.asarray(expectations)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('dataset')
    parser.add_argument('checkpoint', type=Path)
    parser.add_argument('--data-dir', type=Path, default=Path('data'))
    parser.add_argument('--rates', nargs='+', type=float, default=[0, 1e-5, 1e-4, 1e-3])
    args = parser.parse_args()
    if any(not 0 <= rate <= .1 for rate in args.rates):
        parser.error('every rate must be in [0, 0.1]')
    config = json.loads(Path('configs/base/config.json').read_text())
    config = next((item for item in config['runs'] if item['name'] == args.dataset), None)
    if config is None:
        parser.error(f'unknown data set: {args.dataset}')
    with redirect_stdout(sys.stderr):
        loaders = load_data(1, dict(config, data_dir=args.data_dir, num_workers=0))
    fingerprints = split_fingerprints(loaders)
    validate_reference(args.checkpoint, fingerprints)
    params = serialization.msgpack_restore(args.checkpoint.read_bytes())
    predictions = {rate: [] for rate in args.rates}
    truth = []
    for images, labels in loaders[2]:
        pixels = jnp.asarray(images.permute(0, 2, 3, 1).numpy())
        angles = np.asarray(scale_features(cnn_forward(params['cnn'], pixels))[0])
        circuit, observables = export_circuit(angles, params['q'])
        for rate in predictions:
            features = noisy_readout(circuit, observables, rate)
            predictions[rate].append(int(np.argmax(readout_features(features, params['dense_w'].shape[0]) @ params['dense_w'] + params['dense_b'])))
        truth.append(int(labels[0]))
    print(json.dumps({
        'dataset': args.dataset, 'checkpoint': str(args.checkpoint),
        'test_size': len(truth), 'split_sha256': fingerprints,
        'rates': [{
            'p': rate, 'p2': 10 * rate, 'readout_flip': .01 * rate,
            'accuracy': accuracy_score(truth, pred),
            'macro_f1': f1_score(truth, pred, average='macro', zero_division=0),
        } for rate, pred in predictions.items()],
    }, indent=2))


if __name__ == '__main__':
    main()
