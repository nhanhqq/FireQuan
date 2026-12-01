# FireQuan: A Hardware-Aware Hybrid Architecture with CNOT-Free Encoding for Efficient Image Classification

<i>
  Official code repository for the manuscript 
  <b>"FireQuan: A Hardware-Aware Hybrid Architecture with CNOT-Free Encoding for Efficient Image Classification"</b>, submitted to 
  <a href="https://advanced.onlinelibrary.wiley.com/journal/25119044">Advanced Quantum Technologies</a>.
</i>

> Please press ⭐ button and/or cite papers if you feel helpful.

<p align="center">
<img src="https://img.shields.io/github/stars/blackfox20092006/FireQuan">
<img src="https://img.shields.io/github/forks/blackfox20092006/FireQuan">
<img src="https://img.shields.io/github/watchers/blackfox20092006/FireQuan">
</p>

<div align="center">

[![python](https://img.shields.io/badge/-Python_3.10-blue?logo=python&logoColor=white)](https://www.python.org/downloads/)
[![pytorch](https://img.shields.io/badge/Torch_2.0.1-ee4c2c?logo=pytorch&logoColor=white)](https://pytorch.org/get-started/locally/)
[![jax](https://img.shields.io/badge/JAX-0.4.x-purple?logo=jax&logoColor=white)](https://github.com/google/jax)
[![pennylane](https://img.shields.io/badge/PennyLane-0.34.0-yellow?logo=PennyLane&logoColor=white)](https://pennylane.ai/)
[![cuda](https://img.shields.io/badge/-CUDA_11.8-green?logo=nvidia&logoColor=white)](https://developer.nvidia.com/cuda-toolkit-archive)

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
The practical deployment of hybrid quantum–classical models in the Noisy Intermediate-Scale Quantum (NISQ) era is constrained not only by qubit counts but also by circuit depth, coherence time, and the disproportionately high error rates of two-qubit gates. The central challenge is therefore not to demonstrate quantum superiority in isolation, but to design an end-to-end hybrid pipeline that respects these hardware limitations while remaining effective on real-world image classification tasks. To address these challenges, we introduce FireQuan, a hybrid quantum-classical architecture for multi-domain image classification. The framework centers on two contributions: (1) the Fire512 Head, a compact convolutional feature extractor that reduces the number of parameters by up to 98.90% and FLOPs by over 98.00% compared to ResNet50, while preserving network depth for learning complex features; and (2) a patch-based encoding strategy that combines amplitude and angle encoding principles with data re-uploading to load classical features into qubits using only single-qubit rotation gates, thereby eliminating Controlled-NOT (CNOT) gates during the encoding phase. This encoding reduces the physical circuit depth by over 99.60% and the total gate count by over 97.00% relative to Flexible Representation of Quantum Images (FRQI) and Novel Enhanced Quantum Representation (NEQR) for feature vectors of equivalent size. Empirical evaluation across 13 datasets spanning 5 domains demonstrates that FireQuan performs competitively, achieving 95.74% on EuroSAT and 86.70% on PatchCamelyon (PCAM), while outperforming several Quantum Support Vector Machine (QSVM), Quantum Convolutional Neural Network (QCNN), and contemporary hybrid methods. FireQuan also yields a Parameter-Normalized Accuracy that is 89 times higher than that of ResNet50, demonstrating extreme parameter efficiency. These results demonstrate that a hardware-aware hybrid design, which explicitly minimizes two-qubit operations during data encoding and constrains the growth of classical parameters, enables practical and scalable integration of quantum circuits into real-world image classification pipelines under current NISQ limitations.
> 
> *Index Terms: Quantum Machine Learning, Hybrid Quantum-Classical Model, Multi-Domain Image Classification, Patch Embedding, Lightweight Architecture.*

---

## Core Contributions

### 1. Fire512 Head
We design **Fire512 Head**, a compact convolutional backbone based on SqueezeNet. It preserves the necessary network depth required for complex multi-domain feature characterizations while vastly reducing overhead. Compared to ResNet50, Fire512 Head decreases the number of parameters by up to 98.90% and computation (FLOPs) by over 98.00%, solving bottleneck convergence issues in data-scarce environments. 

### 2. Patch-based Encoding Strategy
To effectively address qubit and NISQ hardware constraints, we propose a novel **patch-based encoding strategy**. It uniquely integrates amplitude and angle encoding principles with data re-uploading, allowing for classical features to be mapped directly into quantum states exclusively using single-qubit rotation gates. By strictly bypassing two-qubit Controlled-NOT (CNOT) gates during the encoding phase, our method slashes physical circuit depth by over 99.60% versus established encoding schemas like FRQI/NEQR.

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
  - `infer_fire512.py`: A benchmarking utility calculating parameters, FLOPs, and runtime performance of `Fire512` versus traditional CNN backbones.
  - `test_embedding.py`: A `qiskit`-based script to transpile and measure the physical circuit metrics (Depth, CNOT count, Memory) of our Patch Embedding against other prevalent encoding schemas (FRQI, NEQR, Phase, IQP, etc.).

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
git clone https://github.com/blackfox20092006/FireQuan.git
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

Use `data/<dataset>/{train,val,test}/<class>/` to supply independent splits with matching class folders. With only `train` and `test`, the runner reserves a stratified validation subset from the training folder. An unsplit class-folder dataset receives deterministic stratified train, validation, and test splits. Supply explicit group-aware splits when samples share a patient, slide, or other source.

```bash
python main.py --datasets eurosat pcam --models full matched_mlp --seeds 42
python ablation.py --datasets eurosat --seeds 42
python other_architecture/main.py --datasets eurosat --models qcnn qsvm qae --seeds 42
python scripts/summarize_review.py output/review --seeds 42
```

Run `python main.py --help` for the dataset, model, and output options. Each benchmark run selects its checkpoint by validation accuracy and evaluates it on the test split once. Results and split fingerprints are saved under `output/review/<dataset>/<seed>/`. For a frozen comparison, train `linear` first, then run `full` and `matched_mlp` with `--frozen` using the same dataset, seed, and output path. The manuscript's historical benchmark scores predate this workflow.

### Circuit and noise evaluation

```bash
python hardware.py --seed 42 --shots 256 --sample
python noise_eval.py eurosat output/review/eurosat/42/full.msgpack
```

The circuit report uses a simulated linear coupling map. The noise analysis loads the selected FireQuan checkpoint and checks the split fingerprints before evaluation.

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
**GitHub:** <link>https://github.com/blackfox20092006/</link>
