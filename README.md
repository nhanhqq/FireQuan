# FireQuan: A Compact Hybrid Quantum–Classical Architecture with CNOT-Free State Preparation for Image Classification

<i>
  Official code repository for the manuscript 
  <b>"FireQuan: A Compact Hybrid Quantum–Classical Architecture with CNOT-Free State Preparation for Image Classification"</b>, submitted to
  <a href="https://advanced.onlinelibrary.wiley.com/journal/25119044">Advanced Quantum Technologies</a>.
</i>

> Please press ⭐ button and/or cite papers if you feel helpful.

<p align="center">
<img src="https://img.shields.io/github/stars/nhanhqq/FireQuan">
<img src="https://img.shields.io/github/forks/nhanhqq/FireQuan">
<img src="https://img.shields.io/github/watchers/nhanhqq/FireQuan">
</p>

<div align="center">

[![python](https://img.shields.io/badge/Python-3.11-blue?logo=python&logoColor=white)](https://www.python.org/downloads/)
[![pytorch](https://img.shields.io/badge/PyTorch-ee4c2c?logo=pytorch&logoColor=white)](https://pytorch.org/get-started/locally/)
[![jax](https://img.shields.io/badge/JAX-0.6.2-purple?logo=jax&logoColor=white)](https://github.com/google/jax)
[![pennylane](https://img.shields.io/badge/PennyLane-0.43.0-yellow?logo=PennyLane&logoColor=white)](https://pennylane.ai/)

</div>

<p align="center">
<img src="https://img.shields.io/badge/Last%20updated%20on-03.05.2026-brightgreen?style=for-the-badge">
<img src="https://img.shields.io/badge/Written%20by-Quang%20Nhan%20Hoang-pink?style=for-the-badge"> 
</p>

<div align="center">

[**Abstract**](#Abstract) •
[**Core Contributions**](#core-contributions) •
[**Repository Structure**](#repository-structure--components) •
[**Datasets**](#datasets) •
[**Install**](#install) •
[**Usage**](#usage) •
[**Citation**](#citation) •
[**Contact**](#Contact)

</div>

## Abstract
FireQuan maps 512 convolutional features onto ten qubits using single-qubit rotations. Four variational ring layers and three intervening entangling layers process the encoded state. The classifier reads 30 local Pauli expectations followed by 405 pair correlations, for 435 inputs to its linear layer. Across 13 datasets, the manuscript reports 95.72% accuracy on EuroSAT and 86.68% on PCAM. The finite-shot resource report evaluates all 435 observables at 256 shots per setting, totaling 111,360 shots for one circuit input.
> 
> *Index Terms: Quantum Machine Learning, Hybrid Quantum-Classical Model, Multi-Domain Image Classification, Patch Embedding, Lightweight Architecture.*

---

## Core Contributions

### 1. Fire512 feature extractor
Fire512 maps each $224\times224$ RGB image to 512 pooled channel features using 257,136 trainable parameters. Its multiply-accumulate count is approximately 72.7 million per image.

### 2. Parallel patch encoding
The 512 features are partitioned into ten contiguous groups and encoded as ordered single-qubit rotations. Each feature supplies one rotation angle. The group sizes are 52 for the first two wires and 51 for the remaining eight, giving a maximum logical encoding depth of 52 without two-qubit gates during state preparation.

### 3. Variational processing and resource analysis
Four ring layers and three intervening strongly entangling layers contain 690 trainable angles and 150 logical CNOT gates. The readout contains 30 one-body Pauli expectations and 405 two-body correlations. The repository includes training, evaluation, circuit compilation, and FireQuan noise-evaluation utilities.
---

## Repository Structure & Components

Our codebase is highly modular and organized to support configurable multi-domain experiments and independent benchmark tests. Below is an overview of the key directories:

- `main.py`: The master script to initiate the standard training and evaluation pipeline across configurations defined in JSON files.
- `ablation.py` & `ablation/`: The master script and encapsulated modules for running ablation studies (disabling CNN, Quantum layers, Patch Embedding, etc.) ensuring that ablation logic does not clutter the main execution pipeline.
- `configs/`: Contains JSON files (`base/config.json`, `ablation/config.json`) to control paths, multi-domain dataset configurations, and hyperparameters (e.g., `IMG_SIZE`, `BATCH_SIZE`, `N_QUBITS`).
- `src/`: 
  - `dataloaders/`: Scripts to standardize reading, transforming, and batching various datasets via PyTorch `DataLoader`.
  - `engines/`: Core pipelines for training (`train.py`) and evaluations (`eval.py`). Integrates JAX/Flax loops alongside PyTorch loaders.
  - `models/`: Implementations of quantum observables, the hybrid quantum neural network logic (`qnn.py`), the SqueezeNet-based `Fire512` Head (`fire512head.py`), and the custom Patch Embedding.
- `patch_embedding/`: 
  - `infer_fire512.py`: A benchmarking utility calculating parameters, MACs and runtime performance of `Fire512` versus traditional CNN backbones.
  - `test_embedding.py`: a Qiskit script that compiles the listed state-preparation constructions and reports their gate counts and depths for the configured target.

---

## Datasets

The repository conducts experiments on 13 different multi-domain image datasets. Please follow the official links below to download or inquire about licensing information:

| Domain | Dataset | Total Samples | Classes | Source Link |
| :--- | :--- | :--- | :--- | :--- |
| **Autonomous Driving – Traffic Sign Classification** | GTSRB | 50,000 | 43 | [benchmark.ini.rub.de](https://benchmark.ini.rub.de) |
| | BelgiumTS | 9,000 | 62 | [btsd.ethz.ch](https://btsd.ethz.ch/shareddata/) |
| **Agricultural and Plant Classification** | Fruit360 | 90,000 | 136 | [fruits-360 Github](https://github.com/fruits-360) |
| | PlantVillage | 50,000 | 38 | [Mendeley Data](https://data.mendeley.com/datasets/tywbtsjrjv/1) |
| | DeepWeeds | 17,000 | 9 | [DeepWeeds Github](https://github.com/AlexOlsen/DeepWeeds) |
| **Medical and Biomedical Imaging** | PCAM | 327,680 | 2 | [patchcamelyon](https://patchcamelyon.grand-challenge.org) |
| | ISIC2019 | 25,000 | 8 | [isic-archive](https://challenge.isic-archive.com/data/) |
| | HAM10000 | 10,015 | 7 | [pmc.ncbi.nlm.nih.gov](https://pmc.ncbi.nlm.nih.gov/articles/PMC6091241/#sec16) |
| **Digit and Character Recognition** | EMNIST (By Class) | 814,255 | 62 | [Torchvision Docs](https://docs.pytorch.org/vision/main/generated/torchvision.datasets.EMNIST.html) |
| | SVHN | 600,000 | 10 | [stanford.edu](http://ufldl.stanford.edu/housenumbers/) |
| **Earth Observation Image Classification** | EuroSAT | 27,000 | 10 | [Torchvision Docs](https://docs.pytorch.org/vision/main/generated/torchvision.datasets.EuroSAT.html) |
| | RESISC45 | 31,500 | 45 | [OneDrive Link](https://1drv.ms/u/s!AmgKYzARBl5ca3HNaHIlzp_IXjs) |
| | UC Merced | 2,100 | 21 | [ucmerced.edu](https://faculty.ucmerced.edu/snewsam/) |

---

## Install

### Clone this repository
```bash
git clone https://github.com/nhanhqq/FireQuan.git
cd FireQuan
```

### Create a Python Virtual Environment
We recommend creating an isolated Virtual Environment with `venv` before installing any dependencies, rather than using `conda`:
```bash
python3 -m venv firequan_env
source firequan_env/bin/activate  # On Windows, use: firequan_env\Scripts\activate
```

### Install dependencies

Use Python 3.11 and install the repository requirements:

```bash
python -m pip install -r requirements.txt
```

For NVIDIA GPU runs, use the [PyTorch installation guide](https://pytorch.org/get-started/locally/) and the [JAX installation guide](https://docs.jax.dev/en/latest/installation.html) to select GPU builds compatible with the environment and the JAX version pinned in this repository. The runner prints the detected JAX devices when it starts.

---

## Usage

### Configuration
This repository leverages clean JSON configurations for setting hyperparameters, datasets to run, and input sizes. You can tweak everything dynamically inside `configs/base/config.json`. The primary setup resembles:
```json
{
    "hyperparameters": {
        "N_QUBITS": 10,
        "K_LAYERS": 4,
        "BATCH_SIZE": 64,
        "LEARNING_RATE": 2e-4,
        "EVAL_EVERY_N_EPOCHS": 10,
        "WARMUP_EPOCHS": 2,
        "MIN_LEARNING_RATE": 1e-6,
        "SEED": 42,
        "IMG_SIZE": 224
    }
}
```

### Training and evaluation

Use `data/<dataset>/{train,val,test}/<class>/` to supply independent splits with matching class folders and 70/10/20 proportions. The loader checks these proportions. With only `train` and `test`, test must already contain 20% of all samples and a stratified validation subset is reserved from the training folder. An unsplit class-folder dataset receives deterministic stratified 70/10/20 train, validation, and test splits. The default five training seeds are 41--45. Supply explicit group-aware splits when samples share a patient, slide, or other source.

```bash
python main.py --datasets eurosat pcam --models full matched_mlp
python ablation.py --datasets eurosat
python main.py --datasets eurosat --models resnet18_pretrained
python other_architecture/main.py --datasets eurosat --models qcnn_resnet qsvm_resnet qae_resnet
python scripts/summarize_review.py output/review --seeds 41 42 43 44 45
```

Run `python main.py --help` for the dataset, model, and output options. Each run selects its checkpoint by validation accuracy and evaluates the ideal test metrics once. Results and split fingerprints are saved under `output/review/<dataset>/<seed>/`. For a frozen comparison, train `linear` first, then run `full` and `matched_mlp` with `--frozen` using the same dataset, seed, and output path. The manuscript reports author-run benchmark test metrics as the mean and sample standard deviation across seeds 41, 42, 43, 44, and 45.

The per-run JSON includes the selected validation epoch, split sizes and fingerprints, and final test metrics. The hybrid runner also records the input width of its final linear layer when applicable. FireQuan uses the analytic PennyLane `default.qubit` simulator with parameter-shift differentiation.

### Circuit and noise evaluation

```bash
python hardware.py --seed 42 --shots 256 --sample
python noise_eval.py eurosat output/review/eurosat/42/full.msgpack
```

The circuit report compiles each of the 435 observables on a simulated linear coupling map and samples 256 shots per setting. The noise evaluation applies the specified channel to a selected FireQuan checkpoint and checks its split fingerprints before evaluation.

---

## Citation
If you use this code or concept (Fire512 Head/Patch Embedding) in your research, please consider citing our original manuscript:
```bibtex
Coming soon
```

## Contact
For any information, please contact the corresponding author:

**Quang Nhan Hoang** at AiTA Lab, Faculty of Information Technology, FPT University, Vietnam<br>
**Email:** [xxhoangquangnhanxx@gmail.com](mailto:xxhoangquangnhanxx@gmail.com) or [nhanhqse204283@fpt.edu.vn](mailto:nhanhqse204283@fpt.edu.vn) <br>
**GitHub:** [nhanhqq](https://github.com/nhanhqq)
