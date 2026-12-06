"""Ten-qubit quantum baseline circuits (QCNN variant, QSVM-inspired VQC, QAE-inspired VQC)."""
import jax
import numpy as np
import pennylane as qml

N_QUBITS = 10

dev = qml.device('default.qubit', wires=N_QUBITS)


def conv_10(wires, params):
    qml.U3(*params[:3], wires=wires[0])
    qml.U3(*params[3:6], wires=wires[1])
    qml.CNOT(wires=[wires[1], wires[0]])
    qml.RZ(params[6], wires=wires[0])
    qml.RY(params[7], wires=wires[1])
    qml.CNOT(wires=[wires[0], wires[1]])
    qml.RY(params[8], wires=wires[1])
    qml.CNOT(wires=[wires[1], wires[0]])
    qml.U3(*params[9:12], wires=wires[0])
    qml.U3(*params[12:15], wires=wires[1])


def general_pooling(wires, params):
    qml.ctrl(qml.U3, control=wires[0])(*params[:3], wires=wires[1])
    qml.ctrl(qml.U3, control=wires[0], control_values=[0])(*params[3:6], wires=wires[1])


@qml.qnode(dev, interface='jax', diff_method='parameter-shift')
def qcnn_circuit(inputs, weights):
    qml.AmplitudeEmbedding(inputs, wires=range(N_QUBITS), pad_with=0.0, normalize=True)
    param_idx = 0
    for i in range(0, 10, 2):
        conv_10([i, (i + 1) % 10], weights[param_idx:param_idx + 15])
        param_idx += 15
    for i in range(1, 10, 2):
        conv_10([i, (i + 1) % 10], weights[param_idx:param_idx + 15])
        param_idx += 15
    for i in range(0, 10, 2):
        general_pooling([i, i + 1], weights[param_idx:param_idx + 6])
        param_idx += 6
    return (
        [qml.expval(qml.PauliX(i)) for i in range(1, 10, 2)]
        + [qml.expval(qml.PauliY(i)) for i in range(1, 10, 2)]
        + [qml.expval(qml.PauliZ(i)) for i in range(1, 10, 2)]
    )


def circuit_block_svm(weights_single, weights_ent):
    for i in range(N_QUBITS):
        qml.Hadamard(wires=i)
        qml.RZ(weights_single[i, 0], wires=i)
        qml.RZ(weights_single[i, 1], wires=i)
    for i in range(N_QUBITS - 1):
        qml.CNOT(wires=[i, i + 1])
        qml.RZ(weights_ent[i], wires=i + 1)
        qml.CNOT(wires=[i, i + 1])


@qml.qnode(dev, interface='jax', diff_method='parameter-shift')
def qsvm_circuit(inputs, weights):
    w_single = weights[:, :2 * N_QUBITS].reshape(-1, N_QUBITS, 2)
    w_ent = weights[:, 2 * N_QUBITS:].reshape(-1, N_QUBITS - 1)
    qml.AmplitudeEmbedding(inputs, wires=range(N_QUBITS), pad_with=0.0, normalize=True)
    for layer_idx in range(weights.shape[0]):
        circuit_block_svm(w_single[layer_idx], w_ent[layer_idx])
    return [qml.expval(qml.PauliZ(i)) for i in range(N_QUBITS)]


def circuit_3_encoder(params, wires):
    for layer_params in params:
        for i, wire in enumerate(wires):
            qml.RY(layer_params[i], wires=wire)
        qml.CNOT(wires=[wires[-1], wires[0]])
        for i in range(len(wires) - 1):
            qml.CNOT(wires=[wires[i], wires[i + 1]])


@qml.qnode(dev, interface='jax', diff_method='parameter-shift')
def qae_circuit(inputs, weights):
    qml.AmplitudeEmbedding(inputs, wires=range(N_QUBITS), pad_with=0.0, normalize=True)
    circuit_3_encoder(weights, wires=range(N_QUBITS))
    return (
        [qml.expval(qml.PauliX(i)) for i in range(N_QUBITS)]
        + [qml.expval(qml.PauliY(i)) for i in range(N_QUBITS)]
        + [qml.expval(qml.PauliZ(i)) for i in range(N_QUBITS)]
    )


def init_params_new(key, n_classes, model_name):
    k1, k2, k3 = jax.random.split(key, 3)
    if model_name == 'QCNN':
        w_shape = (10 * 15 + 5 * 6,)
        q_params = jax.random.normal(k1, w_shape) * 0.1
        q_out_dim = 15
    elif model_name == 'QSVM':
        n_layers = 7
        w_shape = (n_layers, 2 * N_QUBITS + (N_QUBITS - 1))
        q_params = jax.random.normal(k1, w_shape) * 0.1
        q_out_dim = 10
    elif model_name == 'QAE':
        n_layers = 18
        w_shape = (n_layers, 10)
        q_params = jax.random.uniform(k1, w_shape, minval=0.0, maxval=2 * np.pi)
        q_out_dim = 30
    else:
        raise ValueError(f'Unknown quantum baseline model: {model_name}')
    dw = jax.random.normal(k2, (q_out_dim, n_classes)) * 0.1
    db = jax.random.normal(k3, (n_classes,)) * 0.1
    return {'q': q_params, 'dense_w': dw, 'dense_b': db}


CIRCUITS = {'qcnn': qcnn_circuit, 'qsvm': qsvm_circuit, 'qae': qae_circuit}
