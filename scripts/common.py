from sklearn.model_selection import train_test_split
import pandas as pd 
import numpy as np
import os
from pathlib import Path

SEED_NUM = 42
VAL_SIZE  = .2
ROOT_DIR  = Path(__file__).resolve().parent.parent
MODELS_DIR = ROOT_DIR / 'models'
SCRIPTS_DIR = ROOT_DIR / 'scripts'
DATA_DIR = ROOT_DIR / 'data'


def load_data(images, boxes):

    # flattening images into 1D array to scale pixel values
    normalized_images  = images.reshape(-1, 225, 225, 3)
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

    return normalized_images, normalized_boxes, labels


def split_indices(labels, VAL_SIZE, SEED_NUM):
    # fixing a stratified train/text split
    idx = np.arange(len(labels))

    return train_test_split(idx, test_size=VAL_SIZE, stratify=labels, random_state=SEED_NUM) 