"""Evaluate trained FireQuan or quantum baseline checkpoints under depolarizing noise."""
import argparse
from contextlib import redirect_stdout
import json
from pathlib import Path
import sys

from flax import serialization
import jax.numpy as jnp
import numpy as np
import pennylane as qml
from qiskit import QuantumCircuit
from qiskit.quantum_info import DensityMatrix, Pauli, Statevector, SuperOp
from sklearn.metrics import accuracy_score, f1_score

from hardware import export_circuit
from src.dataloaders.dataloaders import load_data, split_fingerprints
from src.engines.train import validate_reference
from src.models.observables import readout_features
from src.models.qnn import N_QUBITS, cnn_forward, scale_features


def depolarizing_channel(rate, wires):
    dim = 2 ** wires
    identity_vector = np.eye(dim).reshape(-1)
    replacement = np.outer(identity_vector, identity_vector) / dim
    return SuperOp((1 - rate) * np.eye(dim ** 2) + rate * replacement)


def export_baseline_circuit(qnode, features, weights):
    tape = qml.workflow.construct_tape(qnode)(features, weights)
    unitary = QuantumCircuit(N_QUBITS)
    elementary = {
        'RX', 'RY', 'RZ', 'Rot', 'U3', 'Hadamard', 'PauliX', 'PauliY', 'PauliZ',
        'S', 'T', 'SX', 'CNOT', 'CZ', 'CY', 'GlobalPhase', 'Identity', 'Barrier',
    }
    expanded = qml.tape.QuantumScript(tape.operations).expand(
        depth=6,
        stop_at=lambda op: op.name in elementary,
    )
    for op in expanded.operations:
        wires = list(op.wires)
        if op.name in ('RX', 'RY', 'RZ'):
            getattr(unitary, op.name.lower())(float(op.parameters[0]), wires[0])
        elif op.name == 'Rot':
            phi, theta, omega = (float(p) for p in op.parameters)
            unitary.rz(phi, wires[0])
            unitary.ry(theta, wires[0])
            unitary.rz(omega, wires[0])
        elif op.name == 'U3':
            unitary.u(*(float(p) for p in op.parameters), wires[0])
        elif op.name == 'Hadamard':
            unitary.h(wires[0])
        elif op.name == 'PauliX':
            unitary.x(wires[0])
        elif op.name == 'PauliY':
            unitary.y(wires[0])
        elif op.name == 'PauliZ':
            unitary.z(wires[0])
        elif op.name == 'S':
            unitary.s(wires[0])
        elif op.name == 'T':
            unitary.t(wires[0])
        elif op.name == 'SX':
            unitary.sx(wires[0])
        elif op.name == 'CNOT':
            unitary.cx(*wires)
        elif op.name == 'CZ':
            unitary.cz(*wires)
        elif op.name == 'CY':
            unitary.cy(*wires)
        elif op.name not in ('GlobalPhase', 'Identity', 'Barrier'):
            raise ValueError(f'Unsupported decomposed operation: {op.name}')
    return unitary, tape.observables


def noisy_readout(unitary, observables, rate):
    if rate:
        channels = {
            1: depolarizing_channel(rate, 1),
            2: depolarizing_channel(10 * rate, 2),
        }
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
        expectations.append(value.real * (1 - 0.02 * rate) ** len(factors))
    return np.asarray(expectations)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('dataset')
    parser.add_argument('checkpoint', type=Path)
    parser.add_argument(
        '--model',
        choices=('full', 'qsvm_resnet', 'qcnn_resnet', 'qae_resnet'),
        default='full',
        help='Architecture to evaluate (default: full FireQuan)',
    )
    parser.add_argument(
        '--resnet-checkpoint',
        type=Path,
        help='Fine-tuned ResNet18 checkpoint (.pt) required for *_resnet quantum baselines',
    )
    parser.add_argument('--data-dir', type=Path, default=Path('data'))
    parser.add_argument('--rates', nargs='+', type=float, default=[0, 1e-5, 1e-4, 1e-3])
    args = parser.parse_args()
    if any(not 0 <= rate <= 0.1 for rate in args.rates):
        parser.error('every rate must be in [0, 0.1]')
    if args.model != 'full' and args.resnet_checkpoint is None:
        parser.error('--resnet-checkpoint is required for *_resnet quantum baseline models')

    config = json.loads(Path('configs/base/config.json').read_text(encoding='utf-8'))
    config = next((item for item in config['runs'] if item['name'] == args.dataset), None)
    if config is None:
        parser.error(f'unknown dataset: {args.dataset}')
    with redirect_stdout(sys.stderr):
        loaders = load_data(1, dict(config, data_dir=args.data_dir, num_workers=0))
    fingerprints = split_fingerprints(loaders)
    validate_reference(args.checkpoint, fingerprints)
    params = serialization.msgpack_restore(args.checkpoint.read_bytes())

    extract = None
    qnode = None
    if args.model != 'full':
        from other_architecture.circuits import CIRCUITS
        from src.engines.torch_baselines import resnet_features

        validate_reference(args.resnet_checkpoint, fingerprints)
        base_ds = getattr(loaders[0].dataset, 'dataset', loaders[0].dataset)
        extract = resnet_features(args.resnet_checkpoint, len(base_ds.classes))
        qnode = CIRCUITS[args.model.split('_')[0]]

    predictions = {rate: [] for rate in args.rates}
    truth = []
    for images, labels in loaders[2]:
        pixels = jnp.asarray(images.permute(0, 2, 3, 1).numpy())
        if args.model == 'full':
            angles = np.asarray(scale_features(cnn_forward(params['cnn'], pixels))[0])
            circuit, observables = export_circuit(angles, params['q'])
        else:
            vec = np.asarray(extract(pixels)[0], dtype=np.float64)
            if np.linalg.norm(vec) == 0:
                vec[0] = 1.0
            circuit, observables = export_baseline_circuit(qnode, vec, params['q'])

        for rate in predictions:
            features = noisy_readout(circuit, observables, rate)
            readout = readout_features(features, params['dense_w'].shape[0])
            logits = readout @ params['dense_w'] + params['dense_b']
            predictions[rate].append(int(np.argmax(logits)))
        truth.append(int(labels[0]))

    print(
        json.dumps(
            {
                'dataset': args.dataset,
                'model': args.model,
                'checkpoint': str(args.checkpoint),
                'test_size': len(truth),
                'split_sha256': fingerprints,
                'rates': [
                    {
                        'p': rate,
                        'p2': 10 * rate,
                        'readout_flip': 0.01 * rate,
                        'accuracy': accuracy_score(truth, pred),
                        'macro_f1': f1_score(truth, pred, average='macro', zero_division=0),
                    }
                    for rate, pred in predictions.items()
                ],
            },
            indent=2,
        )
    )


if __name__ == '__main__':
    main()
