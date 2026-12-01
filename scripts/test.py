import numpy as np 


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


def predict_boxes(model):

    evaluate_model(model, X_test, y_test_class, y_test_reg)

    return


def main():

    pred_boxes, scores = predict_boxes(model, images[val_idx])
    ious = compute_iou(boxes[val_idx], pred_boxes)
    print(f"Mean IoU:   {ious.mean():.4f}")
    print(f"IoU >= 0.5: {100 * np.mean(ious >= 0.5):.1f}% of validation images")



if __name__ == "__main__":
    main()