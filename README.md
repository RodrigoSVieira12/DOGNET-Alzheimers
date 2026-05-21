# DEEPpredictAD — DoGNet for Alzheimer's Disease Synapse Detection

AI-driven synapse detection framework for Alzheimer's disease phenotyping, developed as part of the **DEEPpredictAD** project at NOVA Medical School / Instituto Superior Técnico.

> **Authors:**  Rodrigo Vieira (107123), Leonor Belchior (107174), Pedro Marques (105852), 
> **Supervisors:** Cláudia Almeida, Cláudia Lobato, Anton Simões, Telmo Pereira  
> **Course:** 1st Cycle Integrated Project in Biomedical Engineering

---

## Overview

This project modernises and adapts [DoGNet](https://doi.org/10.1371/journal.pcbi.1007012) — a hybrid deep learning framework combining Difference-of-Gaussians filters with convolutional neural networks — for automated synapse detection in multiplexed fluorescence microscopy images of human iPSC-derived cortical neurons.

The goal is to detect early synaptic alterations associated with Alzheimer's disease (AD), specifically in neurons carrying the **CD2AP K633R** mutation, as part of an early-diagnosis phenotyping platform.

### Key results

| Dataset | Precision | Recall | F1-score |
|---|---|---|---|
| Control neurons | 0.673 | 0.748 | 0.724 |
| KR-edited neurons (AD risk) | 0.502 | 0.589 | 0.564 |

---

## Repository structure

```
dognet-master/
├── dognet/                   # Core DoGNet library (modernised for PyTorch)
│   ├── dogs.py               # Difference-of-Gaussians filter implementation
│   ├── gaussians.py          # Gaussian filter utilities
│   ├── networks.py           # Network architecture
│   ├── training.py           # Training loop
│   ├── utils.py              # Helper functions
│   ├── fix_dog_net.py        # Compatibility fixes for modern PyTorch
│   ├── baselines/            # Baseline models for comparison
│   └── data/                 # Data loaders for original DoGNet datasets
├── run/
│   ├── run_dognet_control.py # Training + inference for control samples
│   └── run_dognet_kr.py      # Training + inference for KR-mutation samples
├── notebooks/                # Jupyter notebooks for original datasets
├── datasets/
│   ├── collman15/            # Original DoGNet dataset (see note below)
│   ├── weiler14/             # Original DoGNet dataset (see note below)
│   ├── prism17/              # Original DoGNet dataset (see note below)
│   ├── labtrain/             # ⚠️  Lab data — not included (see below)
│   └── labtest/              # ⚠️  Lab data — not included (see below)
├── results/
│   └── original_datasets/    # Results on the original DoGNet datasets
├── setup.py
└── README.md
```

---

## ⚠️ Data availability

**The lab microscopy images and annotation files are not included in this repository.**

These datasets — fluorescence microscopy images of human iPSC-derived cortical neurons and their ground truth synapse annotations — are proprietary to **NOVA Medical School Research** (Cláudia Almeida lab). They are omitted here as their public release requires explicit permission from the data owners.

If you need access to the data for research purposes, please contact:

> **Cláudia Almeida** — NOVA Medical School Research / iNOVA4Health  
> (Contact details available via [NOVA Medical School](https://www.nms.unl.pt))

The `.gitignore` in this repo is configured to exclude:
- `datasets/labtrain/` and `datasets/labtest/` (images + annotation CSVs/Excel files)
- `results/lab_fine_tuned_rgb_Ctrl/` and `results/lab_fine_tuned_rgb_KR/` (trained model weights and output files derived from lab data)

---

## Installation

**Requirements:** Python 3.7+, PyTorch (with CUDA recommended)

```bash
git clone https://github.com/<your-username>/dognet-master.git
cd dognet-master
pip install numpy scipy scikit-image pandas matplotlib torchvision tifffile
pip install -e .
```

---

## Usage

### With your own data

Place your images and annotation CSV files in the expected directories (see the structure above), then:

```bash
# For control samples
python run/run_dognet_control.py

# For KR-mutation samples
python run/run_dognet_kr.py
```

Edit the path constants at the top of each script to point to your data:

```python
IMAGES_DIR   = "datasets/labtrain/images/..."
CSV_PATH     = "datasets/labtrain/excel_files/results/..."
OUTPUT_DIR   = "results/my_experiment/"
```

**Annotation CSV format:** must contain columns `Source.Name`, `X_(px)`, `Y_(px)`, with two consecutive rows per synapse (one per channel).

### Key parameters

| Parameter | Default | Description |
|---|---|---|
| `patch_size` | 128–256 px | Size of training patches |
| `threshold` | 0.3 | Detection threshold on probability map |
| `n_iterations` | 4000 | Training iterations |

### Outputs

Each run produces:
- `*_prob.png` — probability map
- `*_mask.png` — binary detection mask
- `*_comparison_detailed.png` — overlay of predictions vs ground truth
- `*_detected_synapses.csv` — coordinates of detected synapses
- `results_summary.csv` — per-image precision, recall, F1-score
- `trained_dognet_rgb_improved.pth` — saved model weights

---

## How it works

DoGNet applies **Difference-of-Gaussians (DoG) filters** as reparametrised convolutional kernels, acting as a band-pass filter that suppresses noise and background while highlighting blob-like structures (synaptic puncta). The network is trained end-to-end using binary masks generated from ground truth synapse coordinates.

At inference, a **sliding window** approach processes full-resolution images in overlapping patches, which are recombined via weighted averaging. Local maxima in the resulting probability map are extracted as synapse detections, then evaluated against ground truth using distance-based matching.

For full methodological details, see the [project paper](Poster_PIC_Rodrigo_Pedro_Leonor.pdf).

---

## Original DoGNet datasets

The `collman15`, `weiler14`, and `prism17` dataset files are large binary files from the [original DoGNet repository](https://github.com/Vkulikovskyy/DoGNet) and are excluded from this repo to keep its size manageable. Download them from the original source if you wish to run the original dataset notebooks.

---

## Citation

If you use this code, please cite the original DoGNet paper:

> Kulikov V, Guo S-M, Stone M, Goodman A, Carpenter A, Bathe M, Lempitsky V (2019). *DoGNet: A deep architecture for synapse detection in multiplexed fluorescence images.* PLOS Computational Biology 15(5): e1007012. https://doi.org/10.1371/journal.pcbi.1007012

---

## License

See [LICENSE](LICENSE) for details. The code adaptations in this repository are released for academic use. The lab microscopy data and trained model weights derived from it are not covered by this license and remain the property of NOVA Medical School Research.
