"""
classifier.py -- occupancy classifier (stage 2 of the pipeline).

The classifier never sees the whole image: it sees a crop of the bike rack.
  * training:  crops come from the ground-truth boxes, randomly jittered
               (shifted, scaled, padded) so the classifier learns to cope with
               the imperfect boxes the detector will give it at test time
  * testing:   crops come from the detector's predicted boxes (crop_boxes below)

Labels: 0 = empty, 1 = low, 2 = medium, 3 = high occupancy.
"""
import keras
from keras import layers
import tensorflow as tf
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
from sklearn.utils.class_weight import compute_class_weight
from sklearn.metrics import f1_score

from common import SEED_NUM, MODELS_DIR, DATA_DIR, FIGS_PATH
from common import load_data, load_split


# ---------------- easy-to-edit settings ----------------
CROP_SIZE   = 128     # every rack crop is resized to CROP_SIZE x CROP_SIZE
NUM_CLASSES = 4
PAD         = 0.05    # extra context added around every box, as a fraction of box width/height
                      # (same value at train and test time)
MIN_BOX     = 0.02    # smallest allowed box side (normalized), guards against degenerate predictions

# box jitter used during training (simulates detector errors)
SHIFT_MAX   = 0.10    # box centre moved by up to +-10% of the box width/height
SCALE_MIN   = 0.85    # box width/height multiplied by a factor in [SCALE_MIN, SCALE_MAX]
SCALE_MAX   = 1.20

# photometric augmentation used during training
BRIGHTNESS  = 0.15    # +- added to pixel values
CONTRAST    = 0.25    # contrast factor in [1 - CONTRAST, 1 + CONTRAST]
SATURATION  = 0.30    # saturation factor in [1 - SATURATION, 1 + SATURATION]
# -------------------------------------------------------


# ======================= cropping =======================

def _xywh_to_corners(boxes, pad=PAD):
    """(x, y, w, h) normalized -> (y1, x1, y2, x2) normalized, padded and clipped to the image.
    tf.image.crop_and_resize wants boxes in this (y1, x1, y2, x2) order."""
    x, y, w, h = boxes[:, 0], boxes[:, 1], boxes[:, 2], boxes[:, 3]
    w = tf.maximum(w, MIN_BOX)
    h = tf.maximum(h, MIN_BOX)
    cx, cy = x + w / 2, y + h / 2
    w, h = w * (1 + 2 * pad), h * (1 + 2 * pad)
    y1 = tf.clip_by_value(cy - h / 2, 0.0, 1.0)
    x1 = tf.clip_by_value(cx - w / 2, 0.0, 1.0)
    y2 = tf.clip_by_value(cy + h / 2, 0.0, 1.0)
    x2 = tf.clip_by_value(cx + w / 2, 0.0, 1.0)
    # if clipping squeezed the box to nothing (box fully outside the image), fall back to a tiny box
    y2 = tf.maximum(y2, y1 + MIN_BOX)
    x2 = tf.maximum(x2, x1 + MIN_BOX)
    return tf.stack([y1, x1, y2, x2], axis=1)


def crop_boxes(images, boxes, size=CROP_SIZE, batch_size=64):
    """Deterministic crops (no jitter). Used for validation and by test.py on detector boxes.

    images: (N, H, W, 3) float in [0, 1]
    boxes:  (N, 4) normalized (x, y, w, h) -- ground truth OR detector predictions
    returns (N, size, size, 3) float32
    """
    crops = []
    for start in range(0, len(images), batch_size):
        img = tf.convert_to_tensor(images[start:start + batch_size], tf.float32)
        box = tf.convert_to_tensor(boxes[start:start + batch_size], tf.float32)
        corners = _xywh_to_corners(box)
        crops.append(tf.image.crop_and_resize(img, corners, tf.range(tf.shape(img)[0]), (size, size)).numpy())
    return np.concatenate(crops, axis=0)


def _jitter_boxes(boxes):
    """Randomly shift and rescale a batch of (x, y, w, h) boxes."""
    n = tf.shape(boxes)[0]
    x, y, w, h = boxes[:, 0], boxes[:, 1], boxes[:, 2], boxes[:, 3]
    cx = x + w / 2 + tf.random.uniform([n], -SHIFT_MAX, SHIFT_MAX) * w
    cy = y + h / 2 + tf.random.uniform([n], -SHIFT_MAX, SHIFT_MAX) * h
    w = w * tf.random.uniform([n], SCALE_MIN, SCALE_MAX)
    h = h * tf.random.uniform([n], SCALE_MIN, SCALE_MAX)
    return tf.stack([cx - w / 2, cy - h / 2, w, h], axis=1)


def _photometric(crops):
    """Per-image random flip, brightness, contrast and saturation."""
    n = tf.shape(crops)[0]
    crops = tf.image.random_flip_left_right(crops)   # flips each image independently

    brightness = tf.random.uniform([n, 1, 1, 1], -BRIGHTNESS, BRIGHTNESS)
    contrast = tf.random.uniform([n, 1, 1, 1], 1 - CONTRAST, 1 + CONTRAST)
    saturation = tf.random.uniform([n, 1, 1, 1], 1 - SATURATION, 1 + SATURATION)

    mean = tf.reduce_mean(crops, axis=[1, 2, 3], keepdims=True)
    crops = (crops - mean) * contrast + mean + brightness
    gray = tf.image.rgb_to_grayscale(crops)
    crops = gray + (crops - gray) * saturation
    return tf.clip_by_value(crops, 0.0, 1.0)


def _augment_batch(images, boxes, labels):
    """Training batch: jittered crop from the full image, then photometric augmentation."""
    corners = _xywh_to_corners(_jitter_boxes(boxes))
    crops = tf.image.crop_and_resize(images, corners, tf.range(tf.shape(images)[0]), (CROP_SIZE, CROP_SIZE))
    return _photometric(crops), labels


def make_train_dataset(images, boxes, labels, batch_size, seed):
    ds = tf.data.Dataset.from_tensor_slices((images.astype(np.float32), boxes.astype(np.float32), labels))
    ds = ds.shuffle(len(labels), seed=seed, reshuffle_each_iteration=True)
    ds = ds.batch(batch_size)
    ds = ds.map(_augment_batch, num_parallel_calls=tf.data.AUTOTUNE)   # new random jitter every epoch
    return ds.prefetch(tf.data.AUTOTUNE)


# ======================= model =======================

def conv_block(x, filters, spatial_dropout=0.1):
    for _ in range(2):
        x = layers.Conv2D(filters, (3, 3), padding="same", use_bias=False)(x)
        x = layers.BatchNormalization()(x)
        x = layers.Activation("relu")(x)
    x = layers.MaxPooling2D((2, 2))(x)
    x = layers.SpatialDropout2D(spatial_dropout)(x)
    return x


def build_classifier(crop_size=CROP_SIZE, num_classes=NUM_CLASSES):
    inputs = keras.Input(shape=(crop_size, crop_size, 3))
    x = layers.GaussianNoise(0.02)(inputs)       # only active during training
    x = conv_block(x, 32)                         # 128 -> 64
    x = conv_block(x, 64)                         # 64  -> 32
    x = conv_block(x, 128)                        # 32  -> 16
    x = conv_block(x, 256, spatial_dropout=0.2)   # 16  -> 8
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dropout(0.4)(x)
    x = layers.Dense(128, activation="relu")(x)
    x = layers.Dropout(0.3)(x)
    outputs = layers.Dense(num_classes, activation="softmax", name="occupancy")(x)
    return keras.Model(inputs, outputs, name="classifier")


# ======================= training =======================

def train_classifier(images, boxes, labels, train_idx, val_idx, seed=SEED_NUM, epochs=60,
                     batch_size=32, model_id=0):
    """Train one classifier and save it to models/classifier_<model_id>.keras.

    images: (N, 224, 224, 3) in [0, 1]; boxes: (N, 4) normalized (x, y, w, h); labels: (N,) ints 0-3
    train_idx may contain repeats (bootstrap); val_idx is always the fixed validation split.
    """
    keras.utils.set_random_seed(seed)

    train_ds = make_train_dataset(images[train_idx], boxes[train_idx], labels[train_idx], batch_size, seed)
    # validation uses clean ground-truth crops (no jitter, no augmentation)
    X_val, y_val = crop_boxes(images[val_idx], boxes[val_idx]), labels[val_idx]

    # balance the classes so the rarer occupancy levels are not ignored
    classes = np.arange(NUM_CLASSES)
    present = np.unique(labels[train_idx])
    weights = compute_class_weight("balanced", classes=present, y=labels[train_idx])
    class_weight = {int(c): 1.0 for c in classes}
    class_weight.update({int(c): float(w) for c, w in zip(present, weights)})
    print("Class weights:", class_weight)

    model = build_classifier()
    model.compile(optimizer=keras.optimizers.AdamW(learning_rate=1e-3, weight_decay=1e-4),
                  loss="sparse_categorical_crossentropy",
                  metrics=["accuracy"],
                  jit_compile=False)
    callbacks = [
        keras.callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=5),
        keras.callbacks.EarlyStopping(monitor="val_loss", patience=12, restore_best_weights=True),
    ]
    history = model.fit(train_ds, validation_data=(X_val, y_val), epochs=epochs,
                        class_weight=class_weight, callbacks=callbacks)

    # report weighted F1 (the graded metric) on the ground-truth validation crops
    val_pred = model.predict(X_val, verbose=0).argmax(axis=1)
    print(f"Classifier {model_id} val accuracy:    {np.mean(val_pred == y_val):.4f}")
    print(f"Classifier {model_id} val weighted F1: {f1_score(y_val, val_pred, average='weighted'):.4f}")

    MODELS_DIR.mkdir(exist_ok=True)
    model.save(MODELS_DIR / f"classifier_{model_id}.keras")
    generate_loss_curve_plots(history, model_id=model_id)

    return model, history


def generate_loss_curve_plots(history, model_id=0):
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    for ax, key, name in [(axes[0], "loss", "cross-entropy loss"), (axes[1], "accuracy", "accuracy")]:
        ax.plot(history.history[key], label="train")
        ax.plot(history.history[f"val_{key}"], label="validation")
        ax.set_xlabel("epoch")
        ax.set_ylabel(name)
        ax.xaxis.set_major_locator(MaxNLocator(integer=True))
        ax.legend()
    fig.suptitle(f"Classifier {model_id} learning curves")
    fig.tight_layout()
    FIGS_PATH.mkdir(exist_ok=True)
    fig.savefig(FIGS_PATH / f"classifier_loss_curves_{model_id}.pdf")
    plt.close(fig)


# ======================= inference (used by test.py) =======================

def predict_occupancy(models, images, boxes):
    """Crop each image at its (predicted) box and classify it.

    models: list of loaded classifiers (softmax outputs are averaged if more than one)
    boxes:  (N, 4) normalized (x, y, w, h), normally the detector's predictions
    returns predicted labels (N,) and class probabilities (N, 4)
    """
    crops = crop_boxes(images, boxes)
    probs = np.mean([m.predict(crops, verbose=0) for m in models], axis=0)
    return probs.argmax(axis=1), probs


def main():
    images, boxes, labels = load_data(images=np.load(DATA_DIR / "data_train.npy"),
                                      boxes=pd.read_csv(DATA_DIR / "train_annotations.csv"))
    train_idx, val_idx = load_split()
    train_classifier(images, boxes, labels, train_idx, val_idx)


if __name__ == "__main__":
    main()
