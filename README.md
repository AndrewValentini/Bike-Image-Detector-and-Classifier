# Bike Rack Detection and Occupancy Classification

**EEL 5840 — Fundamentals of Machine Learning | Fall 2026 | University of Florida**

**Authors:** Andrew Valentini, Owen Park, and Yuxuan Wu

**Final report:** [Bike_Rack_Detection_and_Classification_Project_Paper.pdf](Bike_Rack_Detection_and_Classification_Project_Paper.pdf)

## Project Overview

This project implements a two-stage computer vision pipeline that localizes a bike rack in an RGB image and classifies its occupancy into four levels. Both convolutional neural networks (CNNs) are trained from scratch using TensorFlow/Keras, without pretrained weights or transfer learning.

```text
224 x 224 RGB image
        |
        v
Bike rack detector ensemble
        |
        v
Bounding box + agreement-based confidence score
        |
        v
Crop, pad and resize to 128 x 128
        |
        v
Occupancy classifier ensemble
        |
        v
Empty / Low / Medium / High
```

The final configuration reported in the project paper uses three detectors and three classifiers trained with different random seeds (42–44). Bounding box predictions are averaged, and the classifier averages the four-class probability vectors before selecting the most probable class.

## Dataset

The course-provided dataset contains 1,966 annotated RGB images (224 x 224 pixels). Each image has a rack-level bounding box and an occupancy label. A fixed stratified 80/20 split is used for reproducible experiments.

Occupancy is defined as the number of occupied parking positions divided by the total rack capacity. Pixels are normalized to [0, 1], and bounding boxes use normalized `(x, y, width, height)` coordinates, where `(x, y)` is the top-left corner.

No preprocessing objects (scalers, encoders) are needed, so there are no pickle files: preprocessing is fixed (pixels divided by 255, boxes divided by the image width/height) and is done inside `load_data()` in `scripts/common.py`.

Place the original course-provided `data_train.npy` in `data/`. This large file is not committed to GitHub. Keep the original filename and image ordering so it matches `train_annotations.csv` and `split_indices.npz`.

## Repository Structure

```text
.
├── data/
│   ├── data_train.npy          # supplied separately
│   ├── train_annotations.csv
│   └── split_indices.npz
├── scripts/
│   ├── common.py              # preprocessing and data splits
│   ├── detector.py            # detector architecture and training
│   ├── classifier.py          # cropping, augmentation and classification
│   ├── train.py               # training entry point: train()
│   ├── test.py                # end-to-end evaluation: test()
│   └── generate_examples.py   # Fig. 3 of the paper
├── models/                    # final saved Keras models (3 detectors + 3 classifiers)
├── figs/                      # paper figures (confusion matrix, example detections)
├── results/                   # per-configuration predictions, metrics and learning curves
├── logs/                      # Slurm log of the experiment run reported in the paper
├── notebooks/
│   └── generate_confusion.py  # Fig. 2 of the paper
├── Bike_Rack_Detection_and_Classification_Project_Paper.pdf   # final project report
├── requirements.txt
├── train_job.sbatch
├── run_experiments.sbatch
└── README.md
```

## Environment Setup

Use Python 3.11 and the dependencies specified in `requirements.txt` (TensorFlow 2.18.0, Keras 3.15.1, NumPy, pandas, scikit-learn and Matplotlib).

### UF HiPerGator

Run from the repository root. Replace `<username>` with your own account name.

```bash
module load conda
conda create -p /blue/eel5840/<username>/envs/project_env python=3.11 -y
conda activate /blue/eel5840/<username>/envs/project_env
pip install -r requirements.txt
```

### Local environment

```bash
conda create -n bikerack python=3.11 -y
conda activate bikerack
pip install -r requirements.txt
```

### GPU (optional, used for training)

Models were trained on a UF HiPerGator GPU with the CUDA-enabled build of TensorFlow:

```bash
pip install "tensorflow[and-cuda]==2.18.0" keras==3.15.1
```

A GPU is **not** required to run `test.py`: the saved models load and run on CPU with the standard `requirements.txt`.

## Quick Start: Testing and Evaluation

From the repository root, use the saved detector and classifier models in `models/`. Retraining is not required for evaluation if the final checkpoints are present.

### Evaluate an external labeled test set

```bash
python scripts/test.py --data path/to/test.npy --labels path/to/test_annotations.csv --output predictions.csv
```

Both input files must follow the training dataset format. Image arrays must correspond row-for-row to the CSV annotations. The annotation CSV includes `bbox_x`, `bbox_y`, `bbox_width`, `bbox_height`, `image_width`, `image_height`, and `label_name`. Coordinates in the input CSV are in pixels; preprocessing normalizes them.

### Evaluate the fixed validation split

With `data/data_train.npy` installed:

```bash
python scripts/test.py --output validation_predictions.csv
```

The evaluation prints mean IoU, the fraction of predictions with IoU >= 0.5, AP@0.5, weighted F1-score and classification accuracy. The prediction CSV contains one row per image with the predicted bounding box (normalized `x, y, width, height`), the detection confidence, the **predicted occupancy label** (0 = empty, 1 = low, 2 = medium, 3 = high) and the true label.

The Python entry point is `test(npy_path=None, csv_path=None, output_path="predictions.csv")` in `scripts/test.py`. It returns predicted boxes, confidence scores, predicted labels and a dictionary containing AP@0.5, weighted F1, accuracy and mean IoU.

Evaluation runs on CPU in seconds; no GPU is needed.

## Training

```bash
python scripts/train.py [options]
```

| Option | Default | Description |
|---|---|---|
| `--detector` | off | Train only the detector (if used alone) |
| `--classifier` | off | Train only the classifier (if used alone) |
| Neither flag | | Train both stages |
| `--epochs N` | 60 | Maximum detector epochs |
| `--classifier-epochs N` | 120 | Maximum classifier epochs |
| `--n-models N` | 3 | Number of models per stage (3 = final submitted model) |
| `--bootstrap` | off | Resample training indices with replacement |

```bash
# Final submitted model (default): 3 detectors + 3 classifiers, seeds 42-44
python scripts/train.py

# Quick smoke test
python scripts/train.py --epochs 5 --classifier-epochs 5

# Single-model baseline (Table I)
python scripts/train.py --n-models 1

# Bootstrap ensemble (Table I)
python scripts/train.py --bootstrap
```

The defaults are the hyperparameters of the final model in the report: Adam (learning rate 1e-3, halved after 5 epochs without validation improvement), batch size 32, detector early-stopping patience 6 (max 60 epochs), classifier patience 12 (max 120 epochs). Architecture and augmentation settings are constants at the top of `scripts/detector.py` and `scripts/classifier.py`.

The `train()` function in `scripts/train.py` trains either or both stages. The seed ensemble uses the same training split for all members; bootstrap training resamples only the training indices. All configurations use the same validation images.

**Important:** Back up the submitted checkpoints and remove old `.keras` files from `models/` before training a new configuration. The evaluation script loads all matching detector and classifier checkpoints, so leftover files can unintentionally change the ensemble. Save each experiment's checkpoints and predictions separately.

Training saves `detector_<i>.keras` and `classifier_<i>.keras` in `models/`, and learning curves in `figs/` (the curves for the reported runs are in `results/<configuration>/`).

## Reproducing the Paper's Results

`results/<configuration>/` holds the validation predictions (`predictions.csv`), metrics (`metrics.txt`) and learning curves of the three configurations in Table I of the report, and `results/summary.txt` summarizes them. `logs/` contains the full Slurm log of that run. The paper figures are generated by:

```bash
python notebooks/generate_confusion.py    # Fig. 2, confusion matrix
python scripts/generate_examples.py       # Fig. 3, example detections
```

### HiPerGator batch experiments

Set `ENV_PATH` in `run_experiments.sbatch` to your environment and verify the Slurm account, partition and resource settings before submission.

```bash
mkdir -p logs
sbatch run_experiments.sbatch
squeue -u "$USER"
```

The supplied batch script runs the single model, seed ensemble and bootstrap ensemble sequentially. In the supplied repository version, outputs are stored under `results/`, including `results/summary.txt` and per-configuration predictions and metrics. The script moves checkpoints out of `models/` between experiments; restore the selected final checkpoints before testing.