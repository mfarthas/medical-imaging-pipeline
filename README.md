# Medical Image Analysis Pipeline

A reproducible end-to-end pipeline for parsing, preprocessing, and classifying cardiac CT DICOM images.

## Motivation

Cardiovascular disease is the leading cause of death worldwide. Automated analysis of cardiac CT scans
can accelerate diagnosis by flagging anomalous slices for radiologist review, reducing manual workload
and improving throughput. This project demonstrates a clean, interpretable pipeline from raw DICOM
files to a trained anomaly classifier — the kind of foundation that underlies production medical imaging software.

## Setup

```bash
git clone <repo-url>
cd medical-imaging-pipeline
pip install -r requirements.txt
```

## Running the Pipeline

**Step 1 — Generate synthetic data** (skip if you have real DICOM files in `data/raw/`):
```bash
python scripts/generate_synthetic_dicoms.py
```

**Step 2 — Parse DICOMs**:
```bash
python scripts/parse_dicoms.py
```

**Step 3 — Preprocess**:
```bash
python scripts/preprocess.py
```

**Step 4 — Train & evaluate classifier**:
```bash
python scripts/train_classifier.py
```

**Step 5 — Open the notebook**:
```bash
jupyter notebook notebooks/pipeline_walkthrough.ipynb
```

All scripts support `--help` for configurable paths and parameters.

## Results

ROC-AUC: X.XX on synthetic data *(update after running `train_classifier.py`)*

## Tech Stack

![Python](https://img.shields.io/badge/Python-3.10+-blue)
![pydicom](https://img.shields.io/badge/pydicom-2.4+-green)
![SimpleITK](https://img.shields.io/badge/SimpleITK-2.3+-orange)
![scikit-learn](https://img.shields.io/badge/scikit--learn-1.3+-red)

- **pydicom** — DICOM parsing
- **SimpleITK** — image resampling and processing
- **scikit-learn** — RandomForest classifier, ROC-AUC evaluation
- **matplotlib / seaborn** — visualizations
- **pandas** — metadata tables

## License

MIT
