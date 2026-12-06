# FireQuan: A Compact Hybrid Quantum--Classical Architecture with CNOT-Free State Preparation for Multi-Domain Image Classification

<i>
  Official code repository for the manuscript
  <b>"FireQuan: A Compact Hybrid Quantum--Classical Architecture with CNOT-Free State Preparation for Multi-Domain Image Classification"</b>,
  submitted to <a href="https://link.springer.com/journal/11128">Quantum Information Processing</a> (Springer).
</i>

> Please press ⭐ button and/or cite our work if you find this repository helpful.

<p align="center">
  <img src="https://img.shields.io/github/stars/nhanhqq/FireQuan">
  <img src="https://img.shields.io/github/forks/nhanhqq/FireQuan">
  <img src="https://img.shields.io/github/watchers/nhanhqq/FireQuan">
</p>

<div align="center">

[![Python](https://img.shields.io/badge/Python-3.11-3776AB?logo=python&logoColor=white)](https://www.python.org/downloads/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.x-EE4C2C?logo=pytorch&logoColor=white)](https://pytorch.org/get-started/locally/)
[![JAX](https://img.shields.io/badge/JAX-0.6.2-6B4FBB?logo=google&logoColor=white)](https://github.com/jax-ml/jax)
[![Flax](https://img.shields.io/badge/Flax-0.10.7-4285F4)](https://github.com/google/flax)
[![PennyLane](https://img.shields.io/badge/PennyLane-0.43.0-F2C811)](https://pennylane.ai/)
[![Qiskit](https://img.shields.io/badge/Qiskit-2.6.2-6929C4?logo=qiskit&logoColor=white)](https://www.ibm.com/quantum/qiskit)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

</div>

<p align="center">
  <img src="https://img.shields.io/badge/Affiliation-AiTA%20Lab%20%7C%20FPT%20University-blue?style=for-the-badge">
  <img src="https://img.shields.io/badge/Written%20by-Quang%20Nhan%20Hoang-pink?style=for-the-badge">
</p>

<div align="center">

[**Abstract**](#abstract) •
[**Highlights**](#highlights) •
[**Repository Structure**](#repository-structure) •
[**Datasets**](#datasets) •
[**Installation**](#installation) •
[**Usage**](#usage) •
[**Citation**](#citation) •
[**Contact**](#contact)

</div>

---

## Abstract

> Hybrid quantum--classical image classifiers must reconcile high-dimensional convolutional features with the tight qubit and two-qubit gate budgets of noisy intermediate-scale quantum (NISQ) processors. We present **FireQuan**, an end-to-end trainable hybrid architecture coupling the compact 257,136-parameter **Fire512 Head** to a ten-qubit variational quantum classifier. **Patch Embedding** partitions the 512 normalized features into ten contiguous channel groups and loads each group sequentially via single-qubit $R_X$, $R_Y$, and $R_Z$ rotations scheduled in 52 parallel logical layers (compiled depth 158, zero CNOTs during state preparation). A variational circuit comprising four ring layers interleaved with three strongly entangling layers (690 trainable angles, 150 logical CNOTs) processes the encoded product state, and a linear classifier maps 435 one- and two-body Pauli expectations to class logits. Across 13 multi-domain benchmarks evaluated via analytic statevector simulation, FireQuan reaches 95.72% on EuroSAT, 99.15% on PlantVillage, 97.70% on BelgiumTS, 86.68% on PCAM, and 76.42% on HAM10000, matching or surpassing all six evaluated CNN baselines on seven datasets—including all three biomedical benchmarks—while maintaining a compact parameter footprint. We further formalize depolarizing noise sensitivity across $p \in [10^{-5}, 10^{-3}]$ and characterize full-circuit resources, including linear-topology compilation (343 CX gates) and local Pauli measurement grouping (at most 27 settings).
>
> *Keywords: Quantum machine learning, Hybrid quantum--classical architecture, Quantum data encoding, Variational quantum circuit, Multi-domain image classification, NISQ resource analysis.*

---

## Highlights

- **Compact Fire512 Head (`257,136` parameters, `72.7M` MACs):** Maps $224 \times 224 \times 3$ RGB inputs to 512 globally pooled channel features (~1.1% of ResNet50's parameters).
- **CNOT-Free Parallel Patch Embedding:** Partitions the 512 normalized channels into ten contiguous wire blocks (lengths 52 on wires 0--1 and 51 on wires 2--9), loaded via sequential $R_X, R_Y, R_Z$ rotations in logical depth 52 with zero entangling gates during state preparation.
- **Ten-Qubit Variational QNN & 435-Observable Readout:** Four cyclic ring layers interleaved with three Strongly Entangling Layers (`690` trainable angles, `150` logical CNOTs), followed by 30 one-body Pauli expectations and 405 two-body Pauli correlations, trained end to end via PennyLane `diff_method='parameter-shift'` and JAX automatic differentiation.
- **Reproducible Split & Evaluation Protocol:** Deterministic stratified splits with SHA-256 split fingerprinting, validation-only checkpoint selection and early stopping, and single held-out test evaluation across seeds `41--45`.
- **Full-Circuit Compilation & Noise Utilities:** Includes Qiskit linear-topology transpilation (`435`-setting per-observable and `27`-setting grouped local Pauli schedules) and gate-local depolarizing noise evaluation across FireQuan and quantum baselines.

---

## Repository Structure

```text
FireQuan/
├── main.py                         # Unified entry point for FireQuan, classical CNN/ViT, and control runs
├── ablation.py                     # CLI wrapper for architectural ablation and control studies
├── finetune_resnet.py              # Fine-tune ImageNet-pretrained ResNet18 backbones on shared splits
├── hardware.py                     # Qiskit linear-topology compilation & finite-shot sampling (435 or 27 settings)
├── noise_eval.py                   # Gate-local depolarizing & readout noise evaluator (FireQuan & quantum baselines)
├── requirements.txt                # Pinned Python dependencies (JAX 0.6.2, Flax 0.10.7, PennyLane 0.43.0, Qiskit 2.6.2)
├── configs/
│   ├── base/config.json            # Master hyperparameters, paths, and 13-dataset run registry
│   └── ablation/config.json        # Ablation study hyperparameters and target benchmarks
├── src/
│   ├── dataloaders/
│   │   ├── dataloaders.py          # Disjoint train/val/test partitioning + SHA-256 split fingerprinting
│   │   └── transforms.py           # 224x224 preprocessing, data augmentation, and ImageNet normalization
│   ├── models/
│   │   ├── fire512head.py          # Flax Fire512 Head convolutional feature extractor
│   │   ├── qnn.py                  # Patch Embedding, ring + SEL variational QNN, parameter-shift QNode
│   │   ├── observables.py          # 30 one-body + 405 two-body Pauli observable generator
│   │   ├── controls.py             # Ablation, dense MLP, parameter-matched MLP, and baseline wrappers
│   │   └── resnet_extractor.py     # Frozen ResNet18 feature extraction helper
│   ├── engines/
│   │   ├── train.py                # JAX/Flax training loop with validation checkpointing & early stopping
│   │   ├── eval.py                 # JIT-compiled evaluation engine (loss, accuracy, macro-recall, macro-F1)
│   │   └── torch_baselines.py      # PyTorch CNN & Vision Transformer training on shared splits
│   └── utils/
│       ├── logger.py               # Structured logging utility
│       ├── metrics.py              # Accuracy, macro-F1, and macro-recall helpers
│       └── visualization.py        # Training curve and generalization-gap plotting utilities
├── ablation/
│   ├── dataset.py                  # Shared 3-way split loader wrapper for ablations
│   ├── model.py                    # Standalone ablation model module reusing src.models components
│   └── train.py                    # Compatibility entry point delegating to src.engines.train
├── other_architecture/
│   ├── main.py                     # Entry point for QCNN, QSVM, and QAE ten-qubit baselines
│   ├── circuits.py                 # PennyLane QCNN, QSVM-inspired VQC, and QAE-inspired VQC circuits
│   ├── preprocessing.py            # Shared-split ResNet18 feature extraction utility
│   └── {qcnn,qsvm,qae}.py          # Circuit diagram drawing scripts
├── patch_embedding/
│   ├── infer_fire512.py            # Classical backbone profiling (Params, MACs, CPU/GPU latency, weight storage)
│   └── test_embedding.py           # Qiskit transpiled state-preparation comparison (512-dim input)
├── scripts/
│   └── summarize_review.py         # Multi-seed CSV aggregator with split-fingerprint verification
├── results/
│   ├── full_circuit_resources.json # Seed-42 linear-topology compilation & 256-shot sampling report
│   └── figures/                    # Analysis figures
└── output/                         # Saved run logs, metadata JSONs, and model checkpoints
```

---

## Datasets

Experiments span 13 public image classification benchmarks across five domains:

| Domain | Dataset | Total Samples | Classes | Source |
| :--- | :--- | :---: | :---: | :--- |
| **Autonomous Driving -- Traffic Signs** | GTSRB | 50,000 | 43 | [benchmark.ini.rub.de](https://benchmark.ini.rub.de) |
| | BelgiumTS | 9,000 | 62 | [btsd.ethz.ch](https://btsd.ethz.ch/shareddata/) |
| **Agricultural and Plant Classification** | Fruit360 | 90,000 | 136 | [fruits-360 GitHub](https://github.com/fruits-360) |
| | PlantVillage | 50,000 | 38 | [Mendeley Data](https://data.mendeley.com/datasets/tywbtsjrjv/1) |
| | DeepWeeds | 17,000 | 9 | [DeepWeeds GitHub](https://github.com/AlexOlsen/DeepWeeds) |
| **Medical and Biomedical Imaging** | PCAM | 327,680 | 2 | [PatchCamelyon](https://patchcamelyon.grand-challenge.org) |
| | ISIC2019 | 25,000 | 8 | [ISIC Archive](https://challenge.isic-archive.com/data/) |
| | HAM10000 | 10,015 | 7 | [Harvard Dataverse / PMC](https://pmc.ncbi.nlm.nih.gov/articles/PMC6091241/#sec16) |
| **Digit and Character Recognition** | EMNIST (By Class) | 814,255 | 62 | [Torchvision EMNIST](https://docs.pytorch.org/vision/main/generated/torchvision.datasets.EMNIST.html) |
| | SVHN | 600,000 | 10 | [Stanford SVHN](http://ufldl.stanford.edu/housenumbers/) |
| **Earth Observation** | EuroSAT | 27,000 | 10 | [Torchvision EuroSAT](https://docs.pytorch.org/vision/main/generated/torchvision.datasets.EuroSAT.html) |
| | RESISC45 | 31,500 | 45 | [NWPU-RESISC45](https://1drv.ms/u/s!AmgKYzARBl5ca3HNaHIlzp_IXjs) |
| | UC Merced | 2,100 | 21 | [UC Merced Land Use](https://faculty.ucmerced.edu/snewsam/) |

### Expected Data Directory Layout

Place datasets under `data/<dataset_name>/` using any of the three supported layouts:

```text
# Option 1: Explicit train / val / test directories
data/<dataset>/{train,val,test}/<class_name>/*.png

# Option 2: Official train / test directories (10% of train is stratified into val with seed 42; test is untouched)
data/<dataset>/{train,test}/<class_name>/*.png

# Option 3: Unsplit class folders (deterministic stratified 70% train / 10% val / 20% test with seed 42)
data/<dataset>/<class_name>/*.png
```

`src/dataloaders/dataloaders.py` enforces physical-file disjointness across all splits and records SHA-256 split fingerprints in every run summary.

---

## Installation

### 1. Clone the repository

```bash
git clone https://github.com/nhanhqq/FireQuan.git
cd FireQuan
```

### 2. Create a Python 3.11 virtual environment

```bash
python3.11 -m venv firequan_env
source firequan_env/bin/activate  # On Windows: firequan_env\Scripts\activate
```

### 3. Install dependencies

```bash
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

For NVIDIA CUDA execution, install GPU-enabled builds matching your driver following the official [PyTorch](https://pytorch.org/get-started/locally/) and [JAX](https://docs.jax.dev/en/latest/installation.html) installation guides.

---

## Usage

### Configuration

Core hyperparameters and dataset definitions live in `configs/base/config.json`:

```json
{
    "hyperparameters": {
        "N_QUBITS": 10,
        "K_LAYERS": 4,
        "BATCH_SIZE": 64,
        "LEARNING_RATE": 0.0002,
        "EVAL_EVERY_N_EPOCHS": 10,
        "WARMUP_EPOCHS": 2,
        "MIN_LEARNING_RATE": 1e-06,
        "SEED": 42,
        "SEEDS": [41, 42, 43, 44, 45],
        "IMG_SIZE": 224
    }
}
```

### Training and Evaluation

All training runs select checkpoints strictly by validation accuracy (evaluated every 10 epochs and at the final epoch, early stopping patience 5) and evaluate the selected checkpoint once on the held-out test set. Outputs (`<model>.msgpack`/`.pt`, `<model>.txt`, and `<model>.json` with split fingerprints) are written to `output/review/<dataset>/<seed>/`.

```bash
# Train FireQuan across default seeds (41-45)
python main.py --datasets eurosat pcam plantvillage svhn --models full

# Train classical CNN and Vision Transformer baselines from scratch on identical splits
python main.py --datasets eurosat pcam --models squeezenet shufflenet efficientnet mobilenet resnet18 resnet50
python main.py --datasets eurosat pcam --models maxvit_t swin_v2_t vit_b_32

# Run architectural ablations and control variants
python ablation.py --datasets eurosat pcam plantvillage svhn

# Fine-tune ResNet18 backbones and evaluate hybrid quantum baselines (QCNN, QSVM, QAE)
python finetune_resnet.py --datasets eurosat pcam plantvillage svhn
python other_architecture/main.py --datasets eurosat pcam plantvillage svhn --models qcnn_resnet qsvm_resnet qae_resnet

# Evaluate standalone ten-qubit quantum baselines (no classical backbone)
python other_architecture/main.py --datasets eurosat pcam plantvillage svhn --models qcnn qsvm qae

# Aggregate five-seed mean ± sample standard deviation into CSV
python scripts/summarize_review.py output/review --seeds 41 42 43 44 45
```

For frozen-backbone head comparisons (e.g., dense classical heads or parameter-matched MLP controls), train the `linear` model first and then run with `--frozen`:

```bash
python main.py --datasets eurosat --models linear
python main.py --datasets eurosat --models dense_gelu_3 matched_mlp --frozen
```

### Circuit Compilation, Noise Analysis, and Backbone Profiling

```bash
# Full-circuit Qiskit compilation on a 10-qubit linear coupling map (435 per-observable settings, 256 shots/setting)
python hardware.py --seed 42 --shots 256 --sample

# Grouped local Pauli measurement schedule (27 settings, 256 shots/setting -> 6,912 shots/image)
python hardware.py --seed 42 --shots 256 --grouped --sample

# Pre-routing depolarizing noise evaluation (p in {0, 1e-5, 1e-4, 1e-3}, p2 = 10p, readout flip = 0.01p)
python noise_eval.py eurosat output/review/eurosat/42/full.msgpack

# Noise evaluation for hybrid quantum baselines
python noise_eval.py eurosat output/review/eurosat/42/qae_resnet.msgpack \
    --model qae_resnet \
    --resnet-checkpoint output/review/eurosat/42/resnet18_pretrained.pt

# Classical backbone profiling (Fire512 Head vs. CNN backbones) and state-preparation transpilation comparison
python patch_embedding/infer_fire512.py
python patch_embedding/test_embedding.py
```

---

## Citation

If you find FireQuan, Fire512 Head, or Patch Embedding useful in your research, please consider citing our manuscript:

```bibtex
@article{hoang2026firequan,
  title   = {FireQuan: A Compact Hybrid Quantum--Classical Architecture with CNOT-Free State Preparation for Multi-Domain Image Classification},
  author  = {Hoang, Quang Nhan and Pham, Trung Thanh and Nguyen, Nhut Minh and Le, Linh and Hong, Choong Seon and Dang, Duc Ngoc Minh},
  journal = {Quantum Information Processing},
  year    = {2026},
  note    = {Submitted}
}
```

---

## Contact

For questions regarding the manuscript or codebase, please contact:

- **Quang Nhan Hoang** — AiTA Lab, Faculty of Information Technology, FPT University, Ho Chi Minh City, Vietnam  
  Email: [xxhoangquangnhanxx@gmail.com](mailto:xxhoangquangnhanxx@gmail.com) / [nhanhqse204283@fpt.edu.vn](mailto:nhanhqse204283@fpt.edu.vn) | GitHub: [@nhanhqq](https://github.com/nhanhqq)
- **Duc Ngoc Minh Dang** *(Corresponding Author)* — AiTA Lab, Faculty of Information Technology, FPT University, Ho Chi Minh City, Vietnam  
  Email: [ducdnm2@fe.edu.vn](mailto:ducdnm2@fe.edu.vn)
