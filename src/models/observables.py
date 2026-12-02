import pennylane as qml
import json
config_path = 'configs/base/config.json'
with open(config_path, 'r') as f:
    config_hyper = json.load(f)['hyperparameters']
N_QUBITS = config_hyper['N_QUBITS']

def obs_gen(n_qubits=N_QUBITS):
    paulis = (qml.PauliX, qml.PauliY, qml.PauliZ)
    singles = [p(i) for i in range(n_qubits) for p in paulis]
    pairs = [p(i) @ q(j) for i in range(n_qubits) for j in range(i + 1, n_qubits)
             for p in paulis for q in paulis]
    return singles + pairs


def readout_features(features, width, n_qubits=N_QUBITS):
    # Pair-only checkpoints retain the original pair ordering.
    n_pairs = 9 * n_qubits * (n_qubits - 1) // 2
    if features.shape[-1] == n_pairs + 3 * n_qubits and width == n_pairs:
        return features[..., 3 * n_qubits:]
    return features


ALL_OBSERVABLES = obs_gen()
N_QUANTUM_FEATURES = len(ALL_OBSERVABLES)
