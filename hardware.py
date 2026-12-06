"""Estimate full-circuit resources on a configurable linear coupling map."""
import argparse
import json
import math
import time

import numpy as np
import pennylane as qml
from qiskit import QuantumCircuit, transpile
from qiskit.transpiler import CouplingMap

from src.models.observables import readout_features
from src.models.qnn import K_LAYERS, N_QUBITS, count_total_params, quantum_circuit


def export_circuit(angles, weights):
    tape = qml.workflow.construct_tape(quantum_circuit)(angles, weights)
    unitary = QuantumCircuit(N_QUBITS)
    expanded = qml.tape.QuantumScript(tape.operations).expand(
        depth=3, stop_at=lambda op: op.name in {'RX', 'RY', 'RZ', 'CNOT', 'Barrier'}
    )
    for op in expanded.operations:
        wires = list(op.wires)
        if op.name in ('RX', 'RY', 'RZ'):
            getattr(unitary, op.name.lower())(float(op.parameters[0]), wires[0])
        elif op.name == 'CNOT':
            unitary.cx(*wires)
        elif op.name != 'Barrier':
            raise ValueError(f'Unsupported operation {op.name}')

    return unitary, tape.observables


def local_pauli_bases(n_qubits=N_QUBITS):
    """Construct <= 3 + 6 * ceil(log2(n_qubits)) local Pauli bases covering all 1- and 2-body observables."""
    paulis = ('X', 'Y', 'Z')
    bases = [tuple([p] * n_qubits) for p in paulis]
    n_bits = math.ceil(math.log2(n_qubits)) if n_qubits > 1 else 0
    for bit in range(n_bits):
        for axis0 in paulis:
            for axis1 in paulis:
                if axis0 == axis1:
                    continue
                bases.append(tuple(axis1 if ((wire >> bit) & 1) else axis0 for wire in range(n_qubits)))
    return bases


def build_per_observable_settings(unitary, observables):
    settings = []
    for observable in observables:
        factors = getattr(observable, 'operands', (observable,))
        circuit = QuantumCircuit(N_QUBITS, len(factors))
        circuit.compose(unitary, inplace=True)
        for bit, factor in enumerate(factors):
            wire = factor.wires[0]
            if factor.name == 'PauliY':
                circuit.sdg(wire)
            if factor.name in ('PauliX', 'PauliY'):
                circuit.h(wire)
            circuit.measure(wire, bit)
        settings.append(circuit)
    return settings


def build_grouped_settings(unitary, observables):
    bases = local_pauli_bases(unitary.num_qubits)
    settings = []
    for basis in bases:
        circuit = QuantumCircuit(N_QUBITS, N_QUBITS)
        circuit.compose(unitary, inplace=True)
        for wire, axis in enumerate(basis):
            if axis == 'Y':
                circuit.sdg(wire)
            if axis in ('X', 'Y'):
                circuit.h(wire)
            circuit.measure(wire, wire)
        settings.append(circuit)

    assignment = []
    for observable in observables:
        factors = getattr(observable, 'operands', (observable,))
        req = [(factor.wires[0], factor.name[-1]) for factor in factors]
        match = next(
            idx for idx, basis in enumerate(bases)
            if all(basis[wire] == axis for wire, axis in req)
        )
        assignment.append((match, [wire for wire, _ in req]))
    return settings, assignment


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--shots', type=int, default=1024)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--sample', action='store_true', help='Sample all settings locally on an ideal simulator')
    parser.add_argument('--grouped', action='store_true', help='Use 27-setting local Pauli binary-partition grouping')
    parser.add_argument('--checkpoint', help='FireQuan full.msgpack for image-based inference')
    parser.add_argument('--image', help='Path to an input image')
    parser.add_argument('--grayscale', action='store_true')
    args = parser.parse_args()
    if bool(args.checkpoint) != bool(args.image) or (args.image and not args.sample):
        parser.error('image inference requires --checkpoint, --image and --sample')
    if args.shots < 1:
        parser.error('--shots must be positive')

    rng = np.random.default_rng(args.seed)
    weights = rng.normal(0, 0.01, count_total_params(N_QUBITS, K_LAYERS))
    angles = rng.uniform(0, np.pi, 512)
    report_input = 'synthetic angles and weights'
    if args.image:
        from pathlib import Path

        from flax import serialization
        import jax.numpy as jnp
        from PIL import Image

        from src.dataloaders.transforms import get_transforms
        from src.models.qnn import cnn_forward, scale_features

        params = serialization.msgpack_restore(Path(args.checkpoint).read_bytes())
        _, transform = get_transforms(is_grayscale=args.grayscale)
        start_input = time.perf_counter()
        with Image.open(args.image) as image:
            pixels = jnp.asarray(transform(image).permute(1, 2, 0).numpy()[None])
        angles = np.asarray(scale_features(cnn_forward(params['cnn'], pixels))[0])
        classical_seconds = time.perf_counter() - start_input
        weights = params['q']
        report_input = 'checkpoint and image'

    settings_start = time.perf_counter()
    unitary, observables = export_circuit(angles, weights)
    assignment = None
    if args.grouped:
        settings, assignment = build_grouped_settings(unitary, observables)
        schedule_name = 'grouped local Pauli (binary wire partition)'
    else:
        settings = build_per_observable_settings(unitary, observables)
        schedule_name = 'per-observable'
    settings_seconds = time.perf_counter() - settings_start

    start = time.perf_counter()
    compiled = transpile(
        settings,
        basis_gates=['rz', 'sx', 'x', 'cx'],
        coupling_map=CouplingMap.from_line(N_QUBITS),
        optimization_level=1,
        seed_transpiler=args.seed,
        num_processes=1,
    )
    report = {
        'input': report_input,
        'target': 'bidirectional linear coupling, rz/sx/x/cx',
        'readout_schedule': schedule_name,
        'seed': args.seed,
        'logical_cx': unitary.count_ops().get('cx', 0),
        'logical_depth': unitary.depth(),
        'measurement_settings': len(settings),
        'shots_per_setting': args.shots,
        'shots_per_image': len(settings) * args.shots,
        'compiled_depth_min': min(c.depth() for c in compiled),
        'compiled_depth_max': max(c.depth() for c in compiled),
        'compiled_cx_min': min(c.count_ops().get('cx', 0) for c in compiled),
        'compiled_cx_max': max(c.count_ops().get('cx', 0) for c in compiled),
        'compile_seconds': time.perf_counter() - start,
    }
    if args.sample:
        from qiskit.primitives import StatevectorSampler

        # Simulate logical circuits; SWAP routing preserves ideal output distributions.
        start = time.perf_counter()
        results = StatevectorSampler(seed=args.seed).run(settings, shots=args.shots).result()
        if args.grouped:
            counts_by_setting = [item.data.c.get_counts() for item in results]
            estimates = []
            for setting_idx, wires in assignment:
                counts = counts_by_setting[setting_idx]
                expval = sum(
                    ((-1) ** sum(bits[-1 - w] == '1' for w in wires)) * count
                    for bits, count in counts.items()
                ) / args.shots
                estimates.append(expval)
            report['finite_shot_pauli_estimates'] = estimates
        else:
            report['finite_shot_pauli_estimates'] = [
                sum((-1) ** bits.count('1') * count for bits, count in item.data.c.get_counts().items())
                / args.shots
                for item in results
            ]
        sampling_seconds = time.perf_counter() - start
        report['finite_shot_ideal_simulator_seconds'] = sampling_seconds
        if args.image:
            start_readout = time.perf_counter()
            features = np.asarray(report['finite_shot_pauli_estimates'])
            logits = readout_features(features, params['dense_w'].shape[0]) @ params['dense_w'] + params['dense_b']
            report['predicted_class_index'] = int(logits.argmax())
            report['image_inference_seconds_excluding_transpilation'] = (
                classical_seconds + settings_seconds + sampling_seconds + time.perf_counter() - start_readout
            )
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
