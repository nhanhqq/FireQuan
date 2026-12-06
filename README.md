# FireQuan: A Compact Hybrid Quantum–Classical Architecture with CNOT-Free State Preparation for Multi-Domain Image Classification

<i>
  Official code repository for the manuscript
  <b>"FireQuan: A Compact Hybrid Quantum–Classical Architecture with CNOT-Free State Preparation for Multi-Domain Image Classification"</b>, submitted to
  <a href="https://link.springer.com/journal/11128">Quantum Information Processing</a>.
</i>

> Please press ⭐ button and/or cite our paper if you find this repository helpful.

<p align="center">
  <img src="https://img.shields.io/github/stars/nhanhqq/FireQuan" alt="GitHub stars">
  <img src="https://img.shields.io/github/forks/nhanhqq/FireQuan" alt="GitHub forks">
  <img src="https://img.shields.io/github/watchers/nhanhqq/FireQuan" alt="GitHub watchers">
</p>

<div align="center">

[![python](https://img.shields.io/badge/-Python_3.11-blue?logo=python&logoColor=white)](https://www.python.org/downloads/)
[![pytorch](https://img.shields.io/badge/PyTorch_2.x-ee4c2c?logo=pytorch&logoColor=white)](https://pytorch.org/get-started/locally/)
[![jax](https://img.shields.io/badge/JAX_0.6.2-6b4fbb?logo=google&logoColor=white)](https://github.com/jax-ml/jax)
[![pennylane](https://img.shields.io/badge/PennyLane_0.43.0-yellow?logo=pennylane&logoColor=black)](https://pennylane.ai/)
[![qiskit](https://img.shields.io/badge/Qiskit_2.6.2-6929c4?logo=qiskit&logoColor=white)](https://www.ibm.com/quantum/qiskit)
[![license](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

</div>

<p align="center">
  <img src="https://img.shields.io/badge/Last%20updated%20on-12.06.2026-brightgreen?style=for-the-badge" alt="Last updated">
  <img src="https://img.shields.io/badge/Written%20by-Quang%20Nhan%20Hoang-pink?style=for-the-badge" alt="Author">
</p>

<div align="center">

[**Abstract**](#abstract) •
[**Overview**](#overview) •
[**Core Contributions**](#core-contributions) •
[**Repository Structure**](#repository-structure) •
[**Datasets**](#datasets) •
[**Installation**](#installation) •
[**Usage**](#usage) •
[**Results**](#results) •
[**Citation**](#citation) •
[**Contact**](#contact)

</div>

---

## Abstract

> Hybrid quantum–classical image classifiers must reconcile high-dimensional convolutional features with the tight qubit and two-qubit gate budgets of noisy intermediate-scale quantum (NISQ) processors. We present **FireQuan**, an end-to-end trainable hybrid architecture coupling the compact 257,136-parameter **Fire512 Head** to a ten-qubit variational quantum classifier. **Patch Embedding** partitions the 512 normalized features into ten contiguous channel groups and loads each group sequentially via single-qubit $R_X$, $R_Y$, and $R_Z$ rotations scheduled in 52 parallel logical layers (compiled depth 158, zero CNOTs during state preparation). A variational circuit comprising four ring layers interleaved with three strongly entangling layers (690 trainable angles, 150 logical CNOTs) processes the encoded product state, and a linear classifier maps 435 one- and two-body Pauli expectations to class logits. Across 13 multi-domain benchmarks evaluated via analytic statevector simulation, FireQuan reaches **95.72%** on EuroSAT, **99.15%** on PlantVillage, **97.70%** on BelgiumTS, **86.68%** on PCAM, and **76.42%** on HAM10000, matching or surpassing all six evaluated CNN baselines on seven datasets—including all three biomedical benchmarks—while maintaining a compact parameter footprint. We further formalize depolarizing noise sensitivity across $p \in [10^{-5}, 10^{-3}]$ and characterize full-circuit resources, including linear-topology compilation (343 CX gates) and local Pauli measurement grouping (at most 27 settings).
>
> *Keywords: Quantum machine learning, Hybrid quantum–classical architecture, Quantum data encoding, Variational quantum circuit, Multi-domain image classification, NISQ resource analysis.*

---

## Overview

<p align="center">
  <img src="assets/main_pipeline.png" width="950" alt="FireQuan Architecture Overview">
</p>

Overview of **FireQuan**, integrating the 257,136-parameter **Fire512 Head** feature extractor, ten-wire CNOT-free **Patch Embedding**, a ten-qubit variational **Quantum Neural Network** (four ring layers interleaved with three Strongly Entangling Layers), a 435-observable one- and two-body Pauli readout, and a linear classifier trained end to end with the exact parameter-shift rule and JAX automatic differentiation.

---

## Core Contributions

1. **Compact Hybrid Architecture:** Integrates the 257,136-parameter **Fire512 Head** (~1.1% of ResNet50's parameters, ~72.7M MACs) with a ten-qubit variational classifier trained from scratch across 13 multi-domain image benchmarks spanning five application domains.
2. **CNOT-Free Parallel Patch Embedding:** Partitions the 512 globally pooled features into ten contiguous blocks (52 channels on wires 0–1; 51 channels on wires 2–9) loaded sequentially via alternating $R_X$, $R_Y$, and $R_Z$ rotations in logical depth 52 (compiled depth 158, zero CNOTs during state preparation), preparing task-adaptive ten-qubit product states trained end to end with Fire512 Head.
3. **End-to-End Circuit and Noise Characterization:** Separates state-preparation costs from complete variational processing (690 trainable angles, 150 logical CNOTs, 343 compiled CX gates on a linear coupling map), evaluates classification robustness under a formalized gate-local depolarizing noise channel ($p \in [10^{-5}, 10^{-3}]$), and establishes a 27-setting local Pauli measurement grouping reducing per-image shots by 93.79%.

---

## Repository Structure

```text
FireQuan/
├── assets/
│   └── main_pipeline.png               # Overall FireQuan architecture diagram
├── configs/
│   ├── base/config.json                # Master hyperparameters, paths, and 13-dataset registry
│   └── ablation/config.json            # Ablation study hyperparameters and benchmark list
├── src/
│   ├── dataloaders/
│   │   ├── dataloaders.py              # Disjoint train/val/test partitioning + SHA-256 split fingerprinting
│   │   └── transforms.py               # 224x224 preprocessing, augmentation, and ImageNet normalization
│   ├── models/
│   │   ├── fire512head.py              # Flax Fire512 Head convolutional feature extractor
│   │   ├── qnn.py                      # Patch Embedding, ring + SEL variational QNN, parameter-shift QNode
│   │   ├── observables.py              # 30 one-body + 405 two-body Pauli observable generator
│   │   ├── controls.py                 # Ablation, end-to-end dense MLP (1–4 layers, width 1,024), and control wrappers
│   │   └── resnet_extractor.py         # Frozen ResNet18 feature extraction helper
│   ├── engines/
│   │   ├── train.py                    # JAX/Flax training loop with validation checkpointing & early stopping
│   │   ├── eval.py                     # JIT-compiled evaluator (loss, accuracy, macro-recall, macro-F1)
│   │   └── torch_baselines.py          # PyTorch CNN & Vision Transformer training on shared splits
│   └── utils/
│       ├── logger.py                   # Training logger utility
│       ├── metrics.py                  # Accuracy, macro-F1, and macro-recall calculation helpers
│       └── visualization.py            # Loss/accuracy curve and generalization-gap plotting tools
├── ablation/
│   ├── dataset.py                      # Shared 3-way split loader wrapper for ablations
│   ├── model.py                        # Ablation model module reusing src.models components
│   └── train.py                        # Compatibility entry point delegating to src.engines.train
├── other_architecture/
│   ├── main.py                         # Runner for QCNN, QSVM, and QAE ten-qubit baselines
│   ├── circuits.py                     # PennyLane QCNN, QSVM-inspired VQC, and QAE-inspired VQC circuits
│   ├── preprocessing.py                # Shared-split ResNet18 feature extraction utility
│   └── {qcnn,qsvm,qae}.py              # Circuit diagram rendering scripts
├── patch_embedding/
│   ├── infer_fire512.py                # Classical backbone profiling (Params, MACs, latency, weight storage)
│   └── test_embedding.py               # Qiskit transpiled state-preparation comparison (512-dim input)
├── scripts/
│   └── summarize_review.py             # Five-seed CSV aggregator with split-fingerprint verification
├── results/
│   ├── full_circuit_resources.json     # Seed-42 linear-topology compilation & 256-shot sampling report
│   └── figures/                        # Supplementary analysis figures
├── output/                             # Saved checkpoints, logs, and per-run JSON summaries
├── main.py                             # Unified CLI for FireQuan, classical CNN/ViT, and control runs
├── ablation.py                         # CLI wrapper for architectural ablations and controls
├── finetune_resnet.py                  # Fine-tune ImageNet-pretrained ResNet18 backbones on shared splits
├── hardware.py                         # Linear-topology Qiskit compilation & finite-shot sampling (435 or 27 settings)
├── noise_eval.py                       # Pre-routing depolarizing & readout noise evaluator
├── LICENSE                             # MIT License
├── requirements.txt                    # Pinned pip requirements
└── README.md
```

---

## Datasets

Experiments are conducted across 13 public image classification benchmarks spanning five domains:

| Domain | Dataset | Total Samples | Classes | Source |
| :--- | :--- | :---: | :---: | :--- |
| **Autonomous Driving – Traffic Signs** | **GTSRB** | 50,000 | 43 | [benchmark.ini.rub.de](https://benchmark.ini.rub.de) |
| | **BelgiumTS** | 9,000 | 62 | [btsd.ethz.ch](https://btsd.ethz.ch/shareddata/) |
| **Agricultural and Plant Classification** | **Fruit360** | 90,000 | 136 | [fruits-360 GitHub](https://github.com/fruits-360) |
| | **PlantVillage** | 50,000 | 38 | [Mendeley Data](https://data.mendeley.com/datasets/tywbtsjrjv/1) |
| | **DeepWeeds** | 17,000 | 9 | [DeepWeeds GitHub](https://github.com/AlexOlsen/DeepWeeds) |
| **Medical and Biomedical Imaging** | **PCAM** | 327,680 | 2 | [PatchCamelyon](https://patchcamelyon.grand-challenge.org) |
| | **ISIC2019** | 25,000 | 8 | [ISIC Archive](https://challenge.isic-archive.com/data/) |
| | **HAM10000** | 10,015 | 7 | [Harvard Dataverse / PMC](https://pmc.ncbi.nlm.nih.gov/articles/PMC6091241/#sec16) |
| **Digit and Character Recognition** | **EMNIST (By Class)** | 814,255 | 62 | [Torchvision EMNIST](https://docs.pytorch.org/vision/main/generated/torchvision.datasets.EMNIST.html) |
| | **SVHN** | 600,000 | 10 | [Stanford SVHN](http://ufldl.stanford.edu/housenumbers/) |
| **Earth Observation** | **EuroSAT** | 27,000 | 10 | [Torchvision EuroSAT](https://docs.pytorch.org/vision/main/generated/torchvision.datasets.EuroSAT.html) |
| | **RESISC45** | 31,500 | 45 | [NWPU-RESISC45](https://1drv.ms/u/s!AmgKYzARBl5ca3HNaHIlzp_IXjs) |
| | **UC Merced** | 2,100 | 21 | [UC Merced Land Use](https://faculty.ucmerced.edu/snewsam/) |

> **Directory Layout:** Place datasets under `data/<dataset>/` using either explicit `{train,val,test}/<class>/` folders, official `{train,test}/<class>/` folders (10% of `train/` is held out via stratified sampling with seed `42` for validation; `test/` remains untouched), or unsplit `<class>/` folders (deterministic stratified `70%/10%/20%` split with seed `42`). Physical-file disjointness is verified via SHA-256 split fingerprints on every run.

---

## Installation

### Clone the Repository

```bash
git clone https://github.com/nhanhqq/FireQuan.git
cd FireQuan
```

### Option 1: Using `venv` + `pip`

```bash
python3.11 -m venv .venv
source .venv/bin/activate  # On Windows: .venv\Scripts\activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

### Option 2: Using `uv`

```bash
uv venv --python 3.11
source .venv/bin/activate  # On Windows: .venv\Scripts\activate
uv pip install -r requirements.txt
```

For NVIDIA GPU execution, install CUDA-compatible builds following the official [PyTorch](https://pytorch.org/get-started/locally/) and [JAX](https://docs.jax.dev/en/latest/installation.html) installation guides.

---

## Usage

### Multi-Domain Training and Evaluation

Run the paper protocol (seeds `41–45`, `200` epochs, batch size `64`, Adam with 2 warm-up epochs to `2e-4` and cosine decay to `1e-6`, validation checkpointing every 10 epochs with patience `5`, single held-out test evaluation):

```bash
# Train FireQuan across default seeds (41-45)
python main.py --datasets eurosat pcam plantvillage svhn --models full

# Train classical CNN and Vision Transformer baselines from scratch on identical splits
python main.py --datasets eurosat pcam --models squeezenet shufflenet efficientnet mobilenet resnet18 resnet50
python main.py --datasets eurosat pcam --models maxvit_t swin_v2_t vit_b_32

# Run architectural ablations (Table 13) and end-to-end dense MLP head comparisons (Table 14)
python ablation.py --datasets eurosat pcam plantvillage svhn

# Or train specific end-to-end dense MLP heads jointly with Fire512 Head (1-4 hidden layers, width 1,024)
python main.py --datasets eurosat pcam plantvillage svhn --models dense_relu_1 dense_gelu_3 dense_tanh_4

# Fine-tune ResNet18 backbones and evaluate hybrid quantum baselines (QCNN, QSVM, QAE)
python finetune_resnet.py --datasets eurosat pcam plantvillage svhn
python other_architecture/main.py --datasets eurosat pcam plantvillage svhn --models qcnn_resnet qsvm_resnet qae_resnet

# Evaluate standalone ten-qubit quantum circuits (no classical backbone)
python other_architecture/main.py --datasets eurosat pcam plantvillage svhn --models qcnn qsvm qae

# Aggregate five-seed mean ± sample SD into CSV
python scripts/summarize_review.py output/review --seeds 41 42 43 44 45
```

Optional flags:
- `--seeds 41 42 43 44 45`: Explicit list of training seeds.
- `--data-dir ./data`: Root directory containing dataset folders.
- `--output output/review`: Base directory for checkpoints (`<model>.msgpack`/`.pt`), logs (`<model>.txt`), and JSON summaries (`<model>.json`).
- `--frozen`: Optional diagnostic flag to freeze Fire512 Head from a saved `linear.msgpack` checkpoint (disabled by default; FireQuan and all Table 14 `dense_<act>_<depth>` MLP heads train Fire512 Head jointly end to end).

All paper hyperparameters are stored in [`configs/base/config.json`](configs/base/config.json).

### Circuit Compilation, Noise Analysis, and Backbone Profiling

```bash
# Linear-topology compilation & 256-shot ideal sampling (435 per-observable settings -> 111,360 shots/image)
python hardware.py --seed 42 --shots 256 --sample

# Grouped local Pauli measurement schedule (27 settings -> 6,912 shots/image, 93.79% shot reduction)
python hardware.py --seed 42 --shots 256 --grouped --sample

# Formalized depolarizing noise sweep (p in {0, 1e-5, 1e-4, 1e-3}, p2 = 10p, readout flip = 0.01p)
python noise_eval.py eurosat output/review/eurosat/42/full.msgpack

# Noise evaluation for hybrid quantum baselines
python noise_eval.py eurosat output/review/eurosat/42/qae_resnet.msgpack \
    --model qae_resnet \
    --resnet-checkpoint output/review/eurosat/42/resnet18_pretrained.pt

# Classical backbone profiling (Fire512 Head vs. CNN backbones) & state-preparation transpilation comparison
python patch_embedding/infer_fire512.py
python patch_embedding/test_embedding.py
```

### Programmatic Model Usage

```python
import jax
import jax.numpy as jnp

from src.models.qnn import hybrid_model_forward, init_params

key = jax.random.PRNGKey(42)
params = init_params(key, n_classes=10)
images = jnp.ones((4, 224, 224, 3), dtype=jnp.float32)  # [batch, H, W, C]
logits = hybrid_model_forward(params, images)            # [4, 10]
```

---

## Results

Five-seed test performance of **FireQuan** (mean ± sample standard deviation across seeds `41–45`, analytic `default.qubit` statevector simulation, and exact trainable parameter count $257{,}826 + 436C$):

| Domain | Dataset | Classes ($C$) | Accuracy (%) | Macro-F1 (%) | Head Params | Total Params |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **Traffic Signs** | **GTSRB** | 43 | 95.19 ± 0.18 | 90.71 ± 0.25 | 19,438 | 276,574 |
| | **BelgiumTS** | 62 | **97.70 ± 0.12** | **91.21 ± 0.19** | 27,722 | 284,858 |
| **Agriculture** | **Fruit360** | 136 | 96.69 ± 0.16 | 96.10 ± 0.19 | 59,986 | 317,122 |
| | **PlantVillage** | 38 | **99.15 ± 0.14** | **97.98 ± 0.17** | 17,258 | 274,394 |
| | **DeepWeeds** | 9 | **82.18 ± 0.38** | **76.88 ± 0.45** | 4,614 | 261,750 |
| **Medical** | **PCAM** | 2 | **86.68 ± 0.05** | **86.62 ± 0.06** | 1,562 | 258,698 |
| | **ISIC2019** | 8 | **68.71 ± 0.15** | **57.47 ± 0.18** | 4,178 | 261,314 |
| | **HAM10000** | 7 | **76.42 ± 0.22** | **57.65 ± 0.25** | 3,742 | 260,878 |
| **Digits / Chars** | **EMNIST (By Class)** | 62 | 87.05 ± 0.16 | 75.80 ± 0.26 | 27,722 | 284,858 |
| | **SVHN** | 10 | 94.57 ± 0.24 | 94.15 ± 0.27 | 5,050 | 262,186 |
| **Earth Obs.** | **EuroSAT** | 10 | **95.72 ± 0.07** | **95.67 ± 0.08** | 5,050 | 262,186 |
| | **RESISC45** | 45 | 74.22 ± 0.25 | 74.39 ± 0.26 | 20,310 | 277,446 |
| | **UC Merced** | 21 | 64.73 ± 0.45 | 62.89 ± 0.48 | 9,846 | 266,982 |

*Bold entries denote datasets where FireQuan matches or exceeds all six evaluated CNN baselines in both Accuracy and Macro-F1 (7 of 13 benchmarks).*

### End-to-End Circuit Resource Summary (10 Qubits)

| Stage | Qubits | Logical Depth | Logical CNOTs | Compiled Resources (Qiskit 2.6.2, $\{R_Z, SX, X, CX\}$) |
| :--- | :---: | :---: | :---: | :--- |
| **Patch Embedding** | 10 | 52 | 0 | Depth 158, 1,548 native 1Q gates, 0 CNOTs (opt. level 3, unrestricted) |
| **Full FireQuan Circuit** | 10 | 531 | 150 | Depth 942–943, 343 CX gates per circuit (opt. level 1, 10-qubit linear chain) |
| **Pauli Readout (256 shots/setting)** | 10 | — | — | 435 settings (111,360 shots) → **27 grouped settings (6,912 shots, −93.79%)** |

---

## Citation

If you use this codebase or reference **FireQuan** in your research, please consider citing our manuscript:

```bibtex
Coming soon
```

---

## License

This project is released under the [MIT License](LICENSE).

---

## Contact

For questions or inquiries, please contact the authors at **AiTA Lab, Faculty of Information Technology, FPT University, Ho Chi Minh City, Vietnam**:

- **Quang Nhan Hoang:** [nhanhqse204283@fpt.edu.vn](mailto:nhanhqse204283@fpt.edu.vn) · GitHub: [https://github.com/nhanhqq](https://github.com/nhanhqq)
- **Duc Ngoc Minh Dang** *(Corresponding Author)*: [ducdnm2@fe.edu.vn](mailto:ducdnm2@fe.edu.vn)
