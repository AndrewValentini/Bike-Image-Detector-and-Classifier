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
| `--n-models N` | 1 | Number of models to train per type (ensemble size) |
| `--bootstrap` | off | Train each model on a bootstrap resample of the training set |

**Examples**

```bash
python scripts/train.py                                       # train both models
python scripts/train.py --detector                            # detector only
python scripts/train.py --detector --epochs 5                 # quick test run
python scripts/train.py --detector --n-models 3               # 3-model ensemble, different seeds
python scripts/train.py --detector --n-models 3 --bootstrap   # 3-model bootstrapped ensemble
```

**Ensembles and bootstrapping.** With `--n-models N`, N models of each type are trained, each
with a different random seed. Adding `--bootstrap` also trains each model on a resample of the
training set drawn with replacement. Only the training indices are resampled; every model is
validated on the same images from `data/split_indices.npz`.

**Outputs**

- Models are saved to `models/` as `detector_<i>.keras` and `classifier_<i>.keras`,
  where `<i>` is the model number (0, 1, 2, ...).
- Learning curves are saved to `figs/` as `loss_curves_<i>.pdf`.
- **Delete old files in `models/` before training a new ensemble.** Evaluation loads every
  `detector_*.keras` file in that folder, so leftover models from an earlier run would be included.

