# Bike Rack Detection and Occupancy Classification

**University of Florida | EEL 5840 – Fundamentals of Machine Learning | Fall 2026**

**Authors:** Andrew Valentini, Owen Park, and Yuxuan Wu

## Project Overview

This project implements a two-stage convolutional neural network (CNN) pipeline to locate an entire bike rack in an RGB image and classify its occupancy. Both stages are trained from scratch using TensorFlow/Keras without pretrained weights or transfer learning.

1. **Bike rack detection:** regress a normalized bounding box `(x, y, w, h)` and estimate detection confidence from the agreement among ensemble members.
2. **Cropping:** crop the predicted rack region, with padding, and resize it to 128 × 128 pixels.
3. **Occupancy classification:** predict one of four occupancy classes by averaging the class probabilities of the classifier ensemble.

The final model configuration uses three detectors and three classifiers trained with different random seeds (42–44).

## Dataset

The course-provided dataset contains 1,966 annotated RGB images (224 × 224 × 3), each with a rack bounding box and an occupancy label. A fixed stratified 80/20 split contains 1,572 training images and 394 validation images.

| Label | Occupancy | Total | Validation |
|---|---|---:|---:|
| 0 | Empty (0%) | 581 | 116 |
| 1 | Low (0–25%, excluding 0%) | 421 | 84 |
| 2 | Medium (>25–50%) | 302 | 61 |
| 3 | High (>50–100%) | 662 | 133 |
| | **Total** | **1,966** | **394** |

Pixel values are scaled from [0, 255] to [0, 1]. Bounding boxes are normalized relative to the original image dimensions. The training image file is excluded from Git due to its size. Obtain the course-provided file and place it at **`data/data_train.npy`**, keeping its original filename. The annotations and fixed split are included in `data/`.

## Repository Structure

```text
.
├── data/
│   ├── data_train.npy          # Supplied separately
│   ├── train_annotations.csv
│   └── split_indices.npz
├── scripts/
│   ├── common.py              # Data loading, preprocessing, split, resampling
│   ├── detector.py            # Bounding box regression
│   ├── classifier.py          # Cropping and occupancy classification
│   ├── train.py               # Training entry point
│   └── test.py                # End-to-end evaluation
├── models/                   # Saved detector and classifier .keras files
├── figs/                     # Figures and learning curves
├── notebooks/                # Development notebooks
├── requirements.txt
├── run_experiments.sbatch
├── train_job.sbatch
└── README.md
```

## Environment Setup

Python 3.11 is used. Run commands from the repository root. On UF HiPerGator, create the environment in `/blue` (replace `<username>` with your username):

```bash
module load conda
conda create -p /blue/eel5840/<username>/envs/project_env python=3.11 -y
conda activate /blue/eel5840/<username>/envs/project_env
pip install -r requirements.txt
```

For a local installation, use a standard Conda environment instead:

```bash
conda create -n bikerack python=3.11 -y
conda activate bikerack
pip install -r requirements.txt
```

The dependencies are NumPy 1.26.4, pandas 2.2.2, scikit-learn 1.5.1, TensorFlow 2.18.0, and Matplotlib 3.9.0, as specified in `requirements.txt`.

## Training

```bash
python scripts/train.py [options]
```

| Option | Default | Description |
|---|---|---|
| `--detector` | Off | Train only the detector |
| `--classifier` | Off | Train only the classifier |
| Neither flag | — | Train both stages |
| `--epochs N` | 60 | Maximum detector epochs |
| `--classifier-epochs N` | 120 | Maximum classifier epochs |
| `--n-models N` | 1 | Number of models per stage |
| `--bootstrap` | Off | Resample training indices with replacement for each member |

Early stopping may terminate training before the maximum epoch count. The detector uses bounding box regression with mean squared error, mean-box output initialization, and restarts for stalled runs. The classifier uses jittered ground-truth crops, image augmentation, and class-weighted cross-entropy. During inference, only detector-generated crops are used.

```bash
# Single-model baseline
python scripts/train.py

# Quick development run
python scripts/train.py --epochs 5 --classifier-epochs 5

# Three-model seed ensemble (final configuration)
python scripts/train.py --n-models 3

# Three-model bootstrap ensemble
python scripts/train.py --n-models 3 --bootstrap
```

All configurations use the same validation split. Seed ensembling uses the full training split for every member; bootstrapping samples only the training indices with replacement.

Models are saved as `models/detector_<i>.keras` and `models/classifier_<i>.keras`. Detector learning curves are saved under `figs/`.

**Important:** Back up the submitted model files and move old `.keras` files out of `models/` before retraining a different configuration. Evaluation loads all matching model files in that directory. Do not retrain merely to evaluate the submitted models.

## Testing and Evaluation

Evaluate the saved models on the fixed validation split:

```bash
python scripts/test.py --output predictions.csv
```

Evaluate on a separate labeled dataset (replace the paths with the supplied files):

```bash
python scripts/test.py --data path/to/test.npy --labels path/to/annotations.csv --output predictions.csv
```

Both input files must be provided together and must follow the training data format. Images and annotation rows must be aligned. The CSV requires `bbox_x`, `bbox_y`, `bbox_width`, `bbox_height`, `image_width`, `image_height`, and `label_name`.

The test script reports mean IoU, percentage of detections with IoU ≥ 0.5, AP@0.5, and weighted F1-score. It saves normalized predicted box coordinates, detection confidence, predicted occupancy labels, and true labels in the output CSV. The callable `test()` function also returns predicted boxes, confidence scores, predicted labels, and a dictionary of AP@0.5 and weighted F1 scores.

## Experimental Results

Results reported in the project paper on the fixed 394-image validation split:

| Configuration | Mean IoU | IoU ≥ 0.5 | AP@0.5 | Weighted F1 |
|---|---:|---:|---:|---:|
| Single model | 0.541 | 65.2% | 0.450 | 0.653 |
| **Seed ensemble (3 models)** | **0.556** | **67.8%** | **0.539** | **0.673** |
| Bootstrap ensemble (3 models) | 0.554 | 65.2% | 0.497 | 0.646 |

The seed ensemble achieved the strongest overall validation performance. Classification on ground-truth crops achieved a weighted F1 of approximately 0.70, compared with 0.67 on predicted crops. Synthetic perturbation experiments showed greater sensitivity to blur and contrast loss than to additive noise.

These are internal validation results, not the instructor's hidden easy or hard test results. Because the validation split is also used for early stopping and restart decisions, the reported estimates may be optimistic.

## Reproducing the Ensemble Experiments on HiPerGator

Before submission, edit the `ENV_PATH` in `run_experiments.sbatch` to match your environment and confirm the Slurm account, partition, and QoS settings.

```bash
mkdir -p logs
sbatch run_experiments.sbatch
```

The script trains and evaluates the single-model, seed-ensemble, and bootstrap-ensemble configurations sequentially and stores their outputs under `results/`. The summary is saved as `results/summary.txt`.

**Note:** This script moves model files out of `models/` as it runs. Restore the selected final detector and classifier ensemble to `models/` before running the final evaluation or submitting the repository.
