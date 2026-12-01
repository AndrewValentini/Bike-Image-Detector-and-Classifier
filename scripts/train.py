"""
train.py -- trains the bike rack detector and/or the occupancy classifier.

Usage (from the repo root):
    python scripts/train.py                                      # train both
    python scripts/train.py --detector                           # detector only
    python scripts/train.py --classifier                         # classifier only
    python scripts/train.py --epochs 5                           # quick test run
    python scripts/train.py --detector --n-models 3              # 3-model ensemble, different seeds
    python scripts/train.py --detector --n-models 3 --bootstrap  # 3-model bootstrapped ensemble
"""
import argparse
import numpy as np
import pandas as pd

from common import SEED_NUM, DATA_DIR, load_data, load_split, resample_indices
from detector import train_detector, generate_loss_curve_plots


def train(run_detector=True, run_classifier=True, epochs=60, n_models=1, bootstrap=False):
    # load the data and the fixed split once, and share them with both models
    images, boxes, labels = load_data(images=np.load(DATA_DIR / "data_train.npy"),
                                      boxes=pd.read_csv(DATA_DIR / "train_annotations.csv"))
    train_idx, val_idx = load_split()

    if run_classifier:
        from classifier import train_classifier

    for i in range(n_models):
        seed = SEED_NUM + i                                  # defining a different seed for each model (if bootstrapping)
        idx = resample_indices(train_idx, seed, bootstrap)   

        if run_detector:
            print(f"=== Training detector {i + 1}/{n_models} (bootstrap={bootstrap}) ===")
            model, history = train_detector(images, boxes, idx, val_idx,
                                            seed=seed, epochs=epochs, model_id=i)
            generate_loss_curve_plots(history, model_id=i)

        if run_classifier:
            print(f"=== Training classifier {i + 1}/{n_models} (bootstrap={bootstrap}) ===")
            
            train_classifier(images, boxes, labels, idx, val_idx,
                             seed=seed, epochs=epochs, model_id=i)


def main():
    parser = argparse.ArgumentParser(description="Train the detector and/or classifier.")
    parser.add_argument("--detector", action="store_true", help="train only the detector")
    parser.add_argument("--classifier", action="store_true", help="train only the classifier")
    parser.add_argument("--epochs", type=int, default=60, help="maximum training epochs")
    parser.add_argument("--n-models", type=int, default=1, help="number of models per type (ensemble size)")
    parser.add_argument("--bootstrap", action="store_true", help="train each model on a bootstrap resample")
    args = parser.parse_args()

    # if no flag given, train both (the detector and classifier model will give saved separately though)
    run_both = not args.detector and not args.classifier
    train(run_detector=args.detector or run_both,
          run_classifier=args.classifier or run_both,
          epochs=args.epochs,
          n_models=args.n_models,
          bootstrap=args.bootstrap)


if __name__ == "__main__":
    main()