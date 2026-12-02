from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay

# find the repo root from wherever the notebook runs (e.g. notebooks/)
root = Path.cwd()
while not (root / "results").is_dir() and root != root.parent:
    root = root.parent

# the seed ensemble's validation predictions, saved by test.py
preds = pd.read_csv(root / "results" / "ensemble" / "predictions.csv")
y_true = preds["true_label"].to_numpy()
y_pred = preds["predicted_label"].to_numpy()

class_names = ["Empty", "Low", "Medium", "High"]
cm = confusion_matrix(y_true, y_pred, labels=[0, 1, 2, 3])

# serif font, size 8: matches IEEE text
plt.rcParams.update({"font.family": "serif", "font.size": 8})
fig, ax = plt.subplots(figsize=(3.5, 2.75))   # 3.5 in = one IEEE column

ConfusionMatrixDisplay(cm, display_labels=class_names).plot(
    ax=ax, cmap="Blues", colorbar=True, values_format="d")
ax.set_xlabel("Predicted label")
ax.set_ylabel("True label")

# save to figs/ as a vector PDF for the paper
out = root / "figs" / "confusion_matrix.pdf"
out.parent.mkdir(exist_ok=True)
fig.savefig(out, bbox_inches="tight", pad_inches=0.02)
print("Saved", out)
print(cm)