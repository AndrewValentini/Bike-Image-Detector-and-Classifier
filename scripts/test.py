import numpy as np 
from common import load_data, load_split
from common import SEED_NUM, MODELS_DIR, DATA_DIR, FIGS_PATH
import pandas as pd
import keras


def iou(true_box, pred_box):
    x1, y1, w1, h1 = true_box
    x2, y2, w2, h2 = pred_box

    # the overlapping rectangle
    overlap_w = max(0, min(x1 + w1, x2 + w2) - max(x1, x2))
    overlap_h = max(0, min(y1 + h1, y2 + h2) - max(y1, y2))
    overlap = overlap_w * overlap_h

    # area covered by either box
    union = w1 * h1 + w2 * h2 - overlap
    return overlap / union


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

    # standard smoothing: each precision becomes the best precision at or after it
    for i in range(len(precisions) - 2, -1, -1):
        precisions[i] = max(precisions[i], precisions[i + 1])

    return sum(precisions) / len(ious)


def main():

    images, boxes, labels = load_data(images=np.load(DATA_DIR / "data_train.npy"),
                                      boxes=pd.read_csv(DATA_DIR / "train_annotations.csv"))
    train_idx, val_idx = load_split()
    X_val, y_val = images[val_idx], boxes[val_idx]
    model = keras.models.load_model(MODELS_DIR/"detector_0.keras")
    pred_boxes = model.predict(X_val)
    
    ious = np.array([iou(y_val[i], pred_boxes[i]) for i in range(len(y_val))])
    print(f"Mean IoU:   {ious.mean():.4f}")
    print(f"IoU >= 0.5: {100 * np.mean(ious >= 0.5):.1f}% of validation images")

    scores = np.ones(len(ious))     # one model, no confidence output: every prediction gets the same score
    print(f"AP@0.5:     {ap_at_50(ious, scores):.4f}")


if __name__ == "__main__":
    main()