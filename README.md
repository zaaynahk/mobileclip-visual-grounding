# Beyond Accuracy: Evaluating Hard-Negative Training for Fine-Grained Visual Grounding in MobileCLIP

**Zaynah Khan**  
Columbia University  
Deep Learning for Computer Vision — Fall 2026

## Overview

This project investigates whether hard-negative training improves fine-grained visual grounding in MobileCLIP-S0 while keeping its pretrained encoders frozen.

A lightweight residual scoring network with 16,449 trainable parameters is trained on cached image and text embeddings. Three experimental conditions are evaluated:

- Frozen MobileCLIP cosine similarity baseline
- Hard-negative training
- Random-negative training

## Dataset

The dataset consists of 300 manually reviewed image-caption triplets from SugarCrepe, covering 153 attribute examples and 147 spatial examples.

| Split | Examples |
|---|---:|
| Training | 210 |
| Validation | 45 |
| Test | 45 |
| Total | 300 |

The final approved dataset, fixed splits, and manual quality-control records are included in the repository.

## Repository Structure

- `mobileclip_groundingfinalproject.ipynb` — Main project notebook
- `data/` — Curated dataset, splits, candidate filtering, and quality-control records
- `embeddings/` — Cached MobileCLIP-S0 embeddings
- `models/` — Trained hard-negative and random-negative scoring networks
- `figures/` — Experimental figures
- `results/` — Model predictions, statistical comparisons, training histories, and qualitative analyses

## Running the Project

The project was developed in Google Colab using PyTorch.

### 1. Open the notebook

Open `mobileclip_groundingfinalproject.ipynb` in Google Colab.

### 2. Configure the project directory

The original notebook uses Google Drive for file storage. To reproduce the main experiments using the files provided in this repository, execute the following in a new Colab code cell:

```python
import subprocess
import random
import numpy as np
import pandas as pd
import torch
from pathlib import Path

SEED = 42

random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)

PROJECT_DIR = Path("/content/mobileclip-visual-grounding")

if not PROJECT_DIR.exists():
    subprocess.run([
        "git", "clone",
        "https://github.com/zaaynahk/mobileclip-visual-grounding.git",
        str(PROJECT_DIR)
    ], check=True)

SPLIT_PATH = PROJECT_DIR / "data" / "dataset_splits.csv"
EMBEDDING_PATH = PROJECT_DIR / "embeddings" / "mobileclip_embeddings.npz"

dataset_df = pd.read_csv(SPLIT_PATH)
```

### 3. Reproduce the experiments

Beginning with the cell labeled `Experiment 1: Frozen MobileCLIP baseline`, execute the notebook cells sequentially through the prediction transition analysis.

The cached embeddings allow the main training, evaluation, and statistical experiments to run on a CPU without downloading the pretrained MobileCLIP model.

The earlier notebook cells document the original dataset construction, manual quality control, and embedding extraction. These steps do not need to be repeated when using the provided dataset and embeddings.

### 4. Original images

The original COCO images are not included in the repository. They can be obtained from the COCO 2017 validation dataset:

https://cocodataset.org/#download

The images are required for regenerating embeddings, image-based qualitative analysis, and the live demonstration. Place the required images in an `images/` directory and configure the image and project paths accordingly.

## Results

| Model | Test Accuracy | Mean Signed Margin |
|---|---:|---:|
| Frozen baseline | 80.00% | 0.0137 |
| Hard-negative training | 77.78% | 0.0398 |
| Random-negative training | 82.22% | 0.0237 |

Hard-negative training increased the mean signed margin but did not produce a statistically significant improvement in held-out accuracy. Individual prediction changes and exploratory color-binding analysis are included in the results directory.

## References

- Radford et al. (2021). Learning Transferable Visual Models From Natural Language Supervision.
- Vasu et al. (2024). MobileCLIP: Fast Image-Text Models through Multi-Modal Reinforced Training.
- Hsieh et al. (2023). SugarCrepe: Fixing Hackable Benchmarks for Vision-Language Compositionality.
- Lin et al. (2014). Microsoft COCO: Common Objects in Context.
