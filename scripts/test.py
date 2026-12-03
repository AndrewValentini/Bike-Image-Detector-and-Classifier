import argparse
import numpy as np 
from common import load_data, load_split
from common import MODELS_DIR, DATA_DIR
import pandas as pd
import keras
from sklearn.metrics import f1_score, accuracy_score
from classifier import predict_occupancy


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


def test(npy_path=None, csv_path=None, output_path="predictions.csv"):
    """
    Run the full pipeline: detector -> crop at the PREDICTED box -> classifier.

    npy_path, csv_path: data and labels in the same format as the training data
                        (data_train.npy / train_annotations.csv).
                        If not given, the validation split of the training data is used.
    Saves one row per image to output_path and returns the predictions and metric scores.
    """
    # 1. Load the data
    if npy_path is None:
        # development: evaluate on our own validation split
        images, boxes, labels = load_data(images=np.load(DATA_DIR / "data_train.npy"),
                                          boxes=pd.read_csv(DATA_DIR / "train_annotations.csv"))
        train_idx, val_idx = load_split()
        images, boxes, labels = images[val_idx], boxes[val_idx], labels[val_idx]
        print(f"Evaluating on the validation split ({len(labels)} images)")
    else:
        # grading: evaluate on every image in the given files
        images, boxes, labels = load_data(images=np.load(npy_path), boxes=pd.read_csv(csv_path))
        print(f"Evaluating on {npy_path} ({len(labels)} images)")

    # 2. Stage 1 -- detector(s): predict a box for every image
    det_paths = sorted(MODELS_DIR.glob("detector_*.keras"))
    detectors = [keras.models.load_model(p) for p in det_paths]
    print(f"Loaded {len(detectors)} detector(s): {[p.name for p in det_paths]}")

    # clip to [0, 1]: the detector's box output is linear
    all_preds = [np.clip(m.predict(images, verbose=0), 0, 1) for m in detectors]
    pred_boxes = np.mean(all_preds, axis=0)          # average boxes across models

    # confidence score for each box
    if len(detectors) == 1:
        scores = np.ones(len(pred_boxes))            # one model: no confidence output
    else:
        # several models: how well they agree (average IoU of each model's box with the average box)
        scores = np.array([np.mean([iou(pred_boxes[i], p[i]) for p in all_preds])
                           for i in range(len(pred_boxes))])

    # 3. Stage 2 -- classifier(s): classify the crop at the PREDICTED box (not the ground truth)
    clf_paths = sorted(MODELS_DIR.glob("classifier_*.keras"))
    classifiers = [keras.models.load_model(p) for p in clf_paths]
    print(f"Loaded {len(classifiers)} classifier(s): {[p.name for p in clf_paths]}")

    pred_labels, probs = predict_occupancy(classifiers, images, pred_boxes)

    # 4. Metric scores
    ious = np.array([iou(boxes[i], pred_boxes[i]) for i in range(len(boxes))])
    ap50 = ap_at_50(ious, scores)
    f1 = f1_score(labels, pred_labels, average="weighted")
    acc = accuracy_score(labels, pred_labels)

    print(f"Mean IoU:          {ious.mean():.4f}")
    print(f"IoU >= 0.5:        {100 * np.mean(ious >= 0.5):.1f}% of images")
    print(f"AP@0.5:            {ap50:.4f}")
    print(f"Weighted F1:       {f1:.4f}")
    print(f"Accuracy:          {acc:.4f}")

    # 5. Save the predictions (box in normalized x, y, w, h; label 0-3)
    out = pd.DataFrame({
        "bbox_x": pred_boxes[:, 0], "bbox_y": pred_boxes[:, 1],
        "bbox_width": pred_boxes[:, 2], "bbox_height": pred_boxes[:, 3],
        "confidence": scores,
        "predicted_label": pred_labels,
        "true_label": labels,
    })
    out.to_csv(output_path, index=False)
    print(f"Saved predictions to {output_path}")

    return pred_boxes, scores, pred_labels, {"AP@0.5": ap50, "weighted_F1": f1, "accuracy": acc}


def main():
    parser = argparse.ArgumentParser(description="Test the detector + classifier pipeline.")
    parser.add_argument("--data", help="path to the image .npy file (same format as data_train.npy)")
    parser.add_argument("--labels", help="path to the annotation .csv file (same format as train_annotations.csv)")
    parser.add_argument("--output", default="predictions.csv", help="where to save the predictions")
    args = parser.parse_args()

    if (args.data is None) != (args.labels is None):
        parser.error("give both --data and --labels, or neither (to use the validation split)")

    test(args.data, args.labels, args.output)


if __name__ == "__main__":
    main()