from sklearn.model_selection import train_test_split
import pandas as pd 
import numpy as np
from pathlib import Path

SEED_NUM = 42
VAL_SIZE  = .2
ROOT_DIR  = Path(__file__).resolve().parent.parent
MODELS_DIR = ROOT_DIR / 'models'
SCRIPTS_DIR = ROOT_DIR / 'scripts'
DATA_DIR = ROOT_DIR / 'data'
SPLIT_PATH = DATA_DIR / 'split_indices.npz' 
FIGS_PATH = ROOT_DIR / 'figs'


def load_data(images, boxes):

    # flattening images into 1D array to scale pixel values
    normalized_images  = images.reshape(-1, 224, 224, 3)
    # Scaling pixels [0, 255] -> [0, 1]:
    normalized_images = normalized_images.astype(np.float32) / 255.0

    # now normalizing bounding box coordinates to [0, 1]
    # x & width divided by image width, y & height divided by image height
    
    normalized_boxes = boxes.copy()
    to_normalize = ["bbox_x", "bbox_y", "bbox_width", "bbox_height"]
    for quantity in to_normalize: 
        dim = "image_width" if quantity in ("bbox_x", "bbox_width") else "image_height"
        # update quantities in a copy so re-running this cell doesn't normalize twice
        normalized_boxes[quantity] = boxes[quantity] / boxes[dim]

    labels = normalized_boxes["label_name"].to_numpy().astype(int)
    box_array = normalized_boxes[to_normalize].to_numpy(dtype=np.float32)   # keep only the 4 box columns

    return normalized_images, box_array, labels



# generating the split. ONLY RUN THIS ONCE!
def save_split():
    labels = pd.read_csv(DATA_DIR / "train_annotations.csv")["label_name"].to_numpy().astype(int)
    idx = np.arange(len(labels))
    train_idx, val_idx = train_test_split(idx, test_size=VAL_SIZE, stratify=labels, random_state=SEED_NUM)
    np.savez(SPLIT_PATH, train_idx=train_idx, val_idx=val_idx)         
    print(f"Saved {SPLIT_PATH}: {len(train_idx)} train, {len(val_idx)} val")  

# for use in model development
def load_split():
    split = np.load(SPLIT_PATH)                                         
    return split["train_idx"], split["val_idx"]


# NEW: training indices for one ensemble member
def resample_indices(train_idx, seed, bootstrap):
    # bootstrap: draw len(train_idx) indices WITH replacement (some repeat, ~37% left out)
    # otherwise: use the full training set (models differ only by their seed)
    if not bootstrap:
        return train_idx
    rng = np.random.default_rng(seed)
    return rng.choice(train_idx, size=len(train_idx), replace=True)

#if __name__ == "__main__":
#    save_split()