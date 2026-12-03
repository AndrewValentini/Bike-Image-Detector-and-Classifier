# Bike Rack Detection and Occupancy Classification

**EEL 5840 — Fundamentals of Machine Learning | Fall 2026 | University of Florida**

**Authors:** Andrew Valentini, Owen Park, and Yuxuan Wu

**Final report:** [EEL5840_Final_Report.pdf](EEL5840_Final_Report.pdf)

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

| Label | Occupancy | Total | Training | Validation |
|---|---|---:|---:|---:|
| 0 — Empty | 0% | 581 | 465 | 116 |
| 1 — Low | >0% to 25% | 421 | 337 | 84 |
| 2 — Medium | >25% to 50% | 302 | 241 | 61 |
| 3 — High | >50% to 100% | 662 | 529 | 133 |
| **Total** | | **1,966** | **1,572** | **394** |

Occupancy is defined as the number of occupied parking positions divided by the total rack capacity. Pixels are normalized to [0, 1], and bounding boxes use normalized `(x, y, width, height)` coordinates, where `(x, y)` is the top-left corner.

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
│   ├── train.py               # training entry point
│   └── test.py                # end-to-end evaluation
├── models/                    # saved Keras models
├── figs/                      # generated figures and learning curves
├── notebooks/                 # development notebooks
├── requirements.txt
├── train_job.sbatch
├── run_experiments.sbatch
└── README.md
```

## Environment Setup

Use Python 3.11 and the dependencies specified in `requirements.txt` (TensorFlow 2.18.0, NumPy, pandas, scikit-learn and Matplotlib).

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

## Methodology

### Stage 1: Bike Rack Detection

The detector uses convolutional layers, batch normalization, ReLU activations, max pooling, spatial dropout and a fully connected regression head to predict four bounding box parameters. Training uses mean squared error (MSE) and Gaussian input noise (standard deviation 0.02).

The final paper describes a linear output layer initialized around the mean training bounding box, with small initial output weights and predictions clipped to [0, 1] at inference. Early stopping and a restart policy address unsuccessful training runs. Ensemble confidence is the mean IoU between the averaged predicted box and the individual predicted boxes; this measures agreement, not a calibrated probability or a statistical confidence interval.

### Stage 2: Occupancy Classification

The classifier receives a 128 x 128 crop of the rack, with 5% padding per side. It uses four convolutional blocks (32, 64, 128 and 256 filters), global average pooling, dropout, a 128-unit dense layer and a four-class softmax output. Class-weighted cross-entropy accounts for class imbalance.

Training crops are generated from ground-truth boxes with random center and size jitter (up to ±10%), horizontal flips, contrast scaling (0.75–1.25) and brightness offsets (−0.15 to 0.15). During end-to-end evaluation, crops come exclusively from predicted boxes; ground-truth boxes are used only to compute detection metrics.

### Training Settings

| Parameter | Detector | Classifier |
|---|---:|---:|
| Optimizer | Adam | Adam |
| Initial learning rate | 0.001 | 0.001 |
| Batch size | 32 | 32 |
| Maximum epochs | 60 | 120 |
| Early stopping patience | 6 | 12 |
| LR reduction factor | 0.5 | 0.5 |
| LR reduction patience | 5 | 5 |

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

The evaluation reports mean IoU, the fraction of predictions with IoU >= 0.5, AP@0.5 and weighted F1-score. The prediction CSV includes normalized bounding box coordinates, detection confidence, predicted occupancy label and true label.

The Python entry point is `test(npy_path=None, csv_path=None, output_path="predictions.csv")` in `scripts/test.py`. It returns predicted boxes, confidence scores, predicted labels and a dictionary containing AP@0.5 and weighted F1.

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
| `--n-models N` | 1 | Number of models per stage |
| `--bootstrap` | off | Resample training indices with replacement |

```bash
# Single-model baseline
python scripts/train.py

# Quick smoke test
python scripts/train.py --epochs 5 --classifier-epochs 5

# Final seed ensemble
python scripts/train.py --n-models 3

# Bootstrap ensemble
python scripts/train.py --n-models 3 --bootstrap
```

The `train()` function in `scripts/train.py` trains either or both stages. The seed ensemble uses the same training split for all members; bootstrap training resamples only the training indices. All configurations use the same validation images.

**Important:** Back up the submitted checkpoints and remove old `.keras` files from `models/` before training a new configuration. The evaluation script loads all matching detector and classifier checkpoints, so leftover files can unintentionally change the ensemble. Save each experiment's checkpoints and predictions separately.

Training saves `detector_<i>.keras` and `classifier_<i>.keras` in `models/`, and learning curves in `figs/`.

### HiPerGator batch experiments

Set `ENV_PATH` in `run_experiments.sbatch` to your environment and verify the Slurm account, partition and resource settings before submission.

```bash
mkdir -p logs
sbatch run_experiments.sbatch
squeue -u "$USER"
```

The supplied batch script runs the single model, seed ensemble and bootstrap ensemble sequentially. In the supplied repository version, outputs are stored under `results/`, including `results/summary.txt` and per-configuration predictions and metrics. The script moves checkpoints out of `models/` between experiments; restore the selected final checkpoints before testing.

## Experimental Results

The following results are reported in Table II of the final project paper on the fixed 394-image validation split, using the complete detector-to-classifier pipeline.

| Configuration | Mean IoU | IoU >= 0.5 | AP@0.5 | Weighted F1 |
|---|---:|---:|---:|---:|
| Single model | 0.541 | 65.2% | 0.450 | 0.653 |
| **Seed ensemble (3 models per stage)** | **0.556** | **67.8%** | **0.539** | **0.673** |
| Bootstrap ensemble (3 models per stage) | 0.554 | 65.2% | 0.497 | 0.646 |

The seed ensemble achieved the highest observed scores. Relative to the single model, AP@0.5 increased by 0.089 and weighted F1 by 0.020. The final paper reports paired bootstrap confidence intervals based on 2,000 resamples of the validation images; the detection improvement was statistically significant, while the classification improvement was not statistically conclusive. Bootstrap resampling for metric uncertainty is distinct from bootstrap resampling of training data for model ensembling.

The seed ensemble's class-level F1-scores were 0.888 (Empty), 0.541 (Low), 0.450 (Medium), and 0.670 (High). Most classification errors occurred between adjacent occupancy levels.

## Limitations and Reproducibility

- The validation split is also used for early stopping and model selection, so these scores may be optimistic. They are not official hidden-test results.
- Limited data, class imbalance and possible annotation inconsistencies constrain performance.
- The detector predicts one rack per image; ensemble agreement does not establish object presence or guarantee localization accuracy.
- The final paper documents the architecture, training settings, evaluation protocol and statistical analysis. Use the matching final code and checkpoints when reproducing its reported results.

## References

[1] W. Wei, H. Chen, J. Gong, K. Che, W. Ren, and B. Zhang,
"Real-Time Parking Space Detection Based on Deep Learning
and Panoramic Images," *Sensors*, vol. 25, no. 20,
Art. no. 6449, 2025.
[Paper](https://doi.org/10.3390/s25206449) |
[PDF](https://www.mdpi.com/1424-8220/25/20/6449/pdf)

[2] F. G. Yunganina Mamani, G. L. Ccori Coarite,
J. A. Chambi Vilca, A. R. Condori-Coaquira,
D. Mamani-Pari, M. E. Humpiri-Flores, and E. Tocto-Cano,
"Comparative Evaluation of Deep Learning Object Detectors
for Real-Time Parking Occupancy Detection Under Variable
Lighting Conditions," *Sensors*, vol. 26, no. 17,
Art. no. 5329, 2026.
[Paper](https://doi.org/10.3390/s26175329) |
[PDF](https://www.mdpi.com/1424-8220/26/17/5329/pdf)

[3] B. Lakshminarayanan, A. Pritzel, and C. Blundell,
"Simple and Scalable Predictive Uncertainty Estimation
Using Deep Ensembles," in *Advances in Neural Information
Processing Systems (NeurIPS)*, vol. 30, 2017.
[Paper](https://arxiv.org/abs/1612.01474) |
[PDF](https://arxiv.org/pdf/1612.01474)

[4] L. Breiman, "Bagging Predictors,"
*Machine Learning*, vol. 24, pp. 123–140, 1996.
[Paper](https://doi.org/10.1007/BF00058655)

[5] S. Lee, S. Purushwalkam, M. Cogswell, D. Crandall,
and D. Batra, "Why M Heads Are Better than One:
Training a Diverse Ensemble of Deep Networks,"
arXiv:1511.06314, 2015.
[Paper](https://arxiv.org/abs/1511.06314) |
[PDF](https://arxiv.org/pdf/1511.06314)

[6] J. Nixon, B. Lakshminarayanan, and D. Tran,
"Why Are Bootstrapped Deep Ensembles Not Better?"
in *NeurIPS Workshop: I Can't Believe It's Not Better*,
2020.
[PDF](https://openreview.net/references/pdf?id=LxsW_4WUm4)

[7] S. Ren, K. He, R. Girshick, and J. Sun,
"Faster R-CNN: Towards Real-Time Object Detection
with Region Proposal Networks,"
*IEEE Transactions on Pattern Analysis and Machine
Intelligence*, vol. 39, no. 6, pp. 1137–1149, 2017.
[Paper](https://doi.org/10.1109/TPAMI.2016.2577031)

[8] D. P. Kingma and J. Ba,
"Adam: A Method for Stochastic Optimization,"
in *International Conference on Learning
Representations (ICLR)*, 2015.
[Paper](https://arxiv.org/abs/1412.6980) |
[PDF](https://arxiv.org/pdf/1412.6980)
