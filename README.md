# Bike-Image-Detector-and-Classifier
Project developed for EEL 5840 Fundamentals of Machine Learning. Goal: develop model which correctly predicts the location of a bike rack in an image and its occupany.


note that anyone who uses this must import their own copy of the training data file, data_train.npy, and keep its name. This ensures that this file which is too large to be comitted to github is ignored by git.

## Environment Setup

All dependencies are listed in `requirements.txt` (Python 3.11).

1. Create a conda environment (one time only). Store it in `/blue`, since home folders have a small quota:
   ```bash
   module load conda
   conda create -p /blue/eel5840/<username>/envs/project_env python=3.11 -y
   ```

2. Activate it and install the requirements (run from the repo root):
   ```bash
   conda activate /blue/eel5840/<username>/envs/project_env
   pip install -r requirements.txt
   ```

## Training

```bash
python scripts/train.py [options]
```

| Option | Default | Description |
|---|---|---|
| `--detector` | off | Train only the bike rack detector |
| `--classifier` | off | Train only the occupancy classifier |
| *(neither flag)* | | Train both models |
| `--epochs N` | 60 | Maximum training epochs (early stopping may end sooner) |

**Examples**

```bash
python scripts/train.py                          # train both models
python scripts/train.py --detector               # detector only
python scripts/train.py --classifier             # classifier only
python scripts/train.py --detector --epochs 5    # quick test run
```

**Outputs**

- Trained models are saved to `models/` as `detector_0.keras` and `classifier.keras`.
- The detector's learning curves are saved to `figs/loss_curves.pdf`.

Both models use the fixed train/validation split in `data/split_indices.npz`.
