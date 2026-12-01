import numpy as np 
from common import load_data, load_split
from common import MODELS_DIR, DATA_DIR
import pandas as pd
import keras


def iou(true_box, pred_box):
    x1, y1, w1, h1 = true_box
    x2, y2, w2, h2 = pred_box
    overlap_w = max(0, min(x1 + w1, x2 + w2) - max(x1, x2))
    overlap_h = max(0, min(y1 + h1, y2 + h2) - max(y1, y2))
    overlap = overlap_w * overlap_h
    union = w1 * h1 + w2 * h2 - overlap
    return overlap / union if union > 0 else 0.0        

def ap_at_50(ious, scores):
    # sort predictions from most to least confident
    order = np.argsort(-np.array(scores))
    correct = np.array(ious)[order] >= 0.5        # a prediction is correct if IoU >= 0.5

    n_correct = 0
    precisions = []
    for rank, is_correct in enumerate(correct, start=1):
        if is_correct:
            n_correct += 1
            precisions.append(n_correct / rank)    # precision at each correct prediction

    for i in range(len(precisions) - 2, -1, -1):
        precisions[i] = max(precisions[i], precisions[i + 1])

    return sum(precisions) / len(ious)


def main():

    images, boxes, labels = load_data(images=np.load(DATA_DIR / "data_train.npy"),
                                      boxes=pd.read_csv(DATA_DIR / "train_annotations.csv"))
    train_idx, val_idx = load_split()
    X_val, y_val = images[val_idx], boxes[val_idx]

    # loading every saved detector if more than one exists
    model_paths = sorted(MODELS_DIR.glob("detector_*.keras"))
    models = [keras.models.load_model(p) for p in model_paths]
    print(f"Loaded {len(models)} detector(s): {[p.name for p in model_paths]}")

    # generate predictions from each model and average the boxes across models (if bootstrapping is turned on)
    all_preds = [m.predict(X_val) for m in models]
    pred_boxes = np.mean(all_preds, axis=0)

    ious = np.array([iou(y_val[i], pred_boxes[i]) for i in range(len(y_val))])
    print(f"Mean IoU:   {ious.mean():.4f}")
    print(f"IoU >= 0.5: {100 * np.mean(ious >= 0.5):.1f}% of validation images")

    # confidence score for each image
    if len(models) == 1:
        # if one model, no confidence output: every prediction gets the same score
        scores = np.ones(len(ious))
    else:
        # if several models: how well they agree (average IoU of each model's box with the average box)
        scores = np.array([np.mean([iou(pred_boxes[i], p[i]) for p in all_preds])
                           for i in range(len(y_val))])
    print(f"AP@0.5:     {ap_at_50(ious, scores):.4f}")


if __name__ == "__main__":
    main()