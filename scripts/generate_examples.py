from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

root = Path("/blue/eel5840/andrewvalentini/Bike-Image-Detector-and-Classifier")
IMG_SIZE = 224
names = ["Empty", "Low", "Medium", "High"]

images = np.load(root / "data/data_train.npy").reshape(-1, IMG_SIZE, IMG_SIZE, 3)
ann = pd.read_csv(root / "data/train_annotations.csv")
val_idx = np.load(root / "data/split_indices.npz")["val_idx"]
preds = pd.read_csv(root / "results/ensemble/predictions.csv")      # row i = image val_idx[i]

cols = ["bbox_x", "bbox_y", "bbox_width", "bbox_height"]
true_boxes = ann[cols].to_numpy(float)[val_idx] / IMG_SIZE           # normalized like the predictions
pred_boxes = preds[cols].to_numpy()

def iou(a, b):
    ix = max(0, min(a[0] + a[2], b[0] + b[2]) - max(a[0], b[0]))
    iy = max(0, min(a[1] + a[3], b[1] + b[3]) - max(a[1], b[1]))
    return ix * iy / (a[2] * a[3] + b[2] * b[3] - ix * iy)

rows = [0, 1, 2, 3]   # which validation images to show; change to pick others

fig, axes = plt.subplots(1, 4, figsize=(7.16, 2.2))   # 7.16 in = full IEEE page width
for ax, r in zip(axes, rows):
    ax.imshow(images[val_idx[r]])
    for box, color in ((true_boxes[r], "lime"), (pred_boxes[r], "red")):
        x, y, w, h = box * IMG_SIZE   # back to pixel coordinates
        ax.add_patch(Rectangle((x, y), w, h, fill=False, edgecolor=color, linewidth=1.5))
    ax.set_title(f"true: {names[preds['true_label'][r]]} | pred: {names[preds['predicted_label'][r]]}\n"
                 f"IoU = {iou(true_boxes[r], pred_boxes[r]):.2f}, conf. = {preds['confidence'][r]:.2f}",
                 fontsize=7)
    ax.axis("off")
plt.tight_layout()
plt.savefig(root / "figs/example_detections.pdf", bbox_inches="tight")