"""
train.py -- trains the bike rack detector and/or the occupancy classifier.

Usage (from the repo root):
    python scripts/train.py                  # train both
    python scripts/train.py --detector       # detector only
    python scripts/train.py --classifier     # classifier only
    python scripts/train.py --epochs 5       # quick test run
"""
import argparse
import numpy as np
import pandas as pd

from common import DATA_DIR, load_data, load_split
from detector import train_detector, generate_loss_curve_plots
from classifier import train_classifier


def train(run_detector=True, run_classifier=True, epochs=60):
    # load the data and the fixed split once, and share them with both models
    images, boxes, labels = load_data(images=np.load(DATA_DIR / "data_train.npy"),
                                      boxes=pd.read_csv(DATA_DIR / "train_annotations.csv"))
    train_idx, val_idx = load_split()

    if run_detector:
        print("=== Training detector ===")
        model, history = train_detector(images, boxes, train_idx, val_idx, epochs=epochs)
        generate_loss_curve_plots(history)

    if run_classifier:
        print("=== Training classifier ===")
        # the classifier trains on crops from the ground-truth boxes, so it
        # doesn't need the detector's output
        train_classifier(images, boxes, labels, train_idx, val_idx, epochs=epochs)


def main():
    parser = argparse.ArgumentParser(description="Train the detector and/or classifier.")
    parser.add_argument("--detector", action="store_true", help="train only the detector")
    parser.add_argument("--classifier", action="store_true", help="train only the classifier")
    parser.add_argument("--epochs", type=int, default=60, help="maximum training epochs")
    args = parser.parse_args()

    # no flag given -> train both
    run_both = not args.detector and not args.classifier
    train(run_detector=args.detector or run_both,
          run_classifier=args.classifier or run_both,
          epochs=args.epochs)


if __name__ == "__main__":
    main()