"""
classifier.py -- occupancy classifier (stage 2 of the pipeline).

The classifier sees a crop of the bike rack, not the whole image.
  * training: crops come from the ground-truth boxes, randomly shifted and resized
              so the classifier copes with imperfect detector boxes at test time
  * testing:  crops come from the detector's predicted boxes (predict_occupancy below)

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


CROP_SIZE   = 128     # every rack crop is resized to CROP_SIZE x CROP_SIZE
NUM_CLASSES = 4
PAD         = 0.05    # extra context around every box, as a fraction of its width/height
JITTER      = 0.10    # training only: box centre moved, and box size changed, by up to +-10%


def crop_boxes(images, boxes, jitter=0.0):
    """Crop each image at its box and resize to CROP_SIZE x CROP_SIZE.

    images: (N, H, W, 3) in [0, 1]; boxes: (N, 4) normalized (x, y, w, h)
    jitter > 0 randomly shifts and resizes the boxes (training augmentation).
    """
    boxes = tf.convert_to_tensor(boxes, tf.float32)
    x, y, w, h = tf.unstack(boxes, axis=1)
    w, h = tf.maximum(w, 0.02), tf.maximum(h, 0.02)    # guard against degenerate predicted boxes
    cx, cy = x + w / 2, y + h / 2
    if jitter:
        noise = lambda: tf.random.uniform(tf.shape(cx), -jitter, jitter)
        cx, cy = cx + noise() * w, cy + noise() * h
        w, h = w * (1 + noise()), h * (1 + noise())
    w, h = w * (1 + 2 * PAD), h * (1 + 2 * PAD)
    # crop_and_resize wants (y1, x1, y2, x2); clipping keeps the crop inside the image
    corners = tf.clip_by_value(tf.stack([cy - h / 2, cx - w / 2, cy + h / 2, cx + w / 2], axis=1), 0.0, 1.0)
    return tf.image.crop_and_resize(images, corners, tf.range(tf.shape(boxes)[0]), (CROP_SIZE, CROP_SIZE))


def augment(images, boxes, labels):
    """Training batch: jittered crop, random flip, brightness and contrast."""
    crops = crop_boxes(images, boxes, jitter=JITTER)
    crops = tf.image.random_flip_left_right(crops)
    n = tf.shape(crops)[0]
    mean = tf.reduce_mean(crops, axis=[1, 2, 3], keepdims=True)
    crops = (crops - mean) * tf.random.uniform([n, 1, 1, 1], 0.75, 1.25) + mean   # contrast
    crops = crops + tf.random.uniform([n, 1, 1, 1], -0.15, 0.15)                  # brightness
    return tf.clip_by_value(crops, 0.0, 1.0), labels


def conv_block(x, filters, spatial_dropout=0.1):
    for _ in range(2):
        x = layers.Conv2D(filters, (3, 3), padding="same", use_bias=False)(x)
        x = layers.BatchNormalization()(x)
        x = layers.Activation("relu")(x)
    x = layers.MaxPooling2D((2, 2))(x)
    x = layers.SpatialDropout2D(spatial_dropout)(x)
    return x


def build_classifier():
    inputs = keras.Input(shape=(CROP_SIZE, CROP_SIZE, 3))
    x = inputs
    for filters in (32, 64, 128, 256):    # 128 -> 64 -> 32 -> 16 -> 8
        x = conv_block(x, filters)
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dropout(0.4)(x)
    x = layers.Dense(128, activation="relu")(x)
    x = layers.Dropout(0.3)(x)
    outputs = layers.Dense(NUM_CLASSES, activation="softmax", name="occupancy")(x)
    return keras.Model(inputs, outputs, name="classifier")


def train_classifier(images, boxes, labels, train_idx, val_idx, seed=SEED_NUM, epochs=120,
                     batch_size=32, model_id=0):
    keras.utils.set_random_seed(seed)

    # new random crops every epoch; validation uses clean ground-truth crops
    train_ds = (tf.data.Dataset.from_tensor_slices((images[train_idx], boxes[train_idx], labels[train_idx]))
                .shuffle(len(train_idx), seed=seed)
                .batch(batch_size)
                .map(augment, num_parallel_calls=tf.data.AUTOTUNE)
                .prefetch(tf.data.AUTOTUNE))
    X_val, y_val = crop_boxes(images[val_idx], boxes[val_idx]), labels[val_idx]

    # balance the classes so the rarer occupancy levels are not ignored
    weights = compute_class_weight("balanced", classes=np.arange(NUM_CLASSES), y=labels[train_idx])
    class_weight = dict(enumerate(weights))

    model = build_classifier()
    model.compile(optimizer=keras.optimizers.Adam(learning_rate=1e-3),
                  loss="sparse_categorical_crossentropy", metrics=["accuracy"], jit_compile=False)
    callbacks = [
        keras.callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=5),
        keras.callbacks.EarlyStopping(monitor="val_loss", patience=12, restore_best_weights=True),
    ]
    history = model.fit(train_ds, validation_data=(X_val, y_val), epochs=epochs,
                        class_weight=class_weight, callbacks=callbacks, verbose=2)

    val_pred = model.predict(X_val, verbose=0).argmax(axis=1)
    print(f"Classifier {model_id} val weighted F1 (ground-truth crops): "
          f"{f1_score(y_val, val_pred, average='weighted'):.4f}")

    MODELS_DIR.mkdir(exist_ok=True)
    model.save(MODELS_DIR / f"classifier_{model_id}.keras")
    generate_loss_curve_plots(history, model_id=model_id)
    return model, history


def generate_loss_curve_plots(history, model_id=0):
    plt.figure(figsize=(6, 4))
    plt.plot(history.history["loss"], label="train")
    plt.plot(history.history["val_loss"], label="validation")
    plt.xlabel("epoch")
    plt.ylabel("cross-entropy loss")
    plt.title(f"Classifier {model_id} learning curves")
    plt.legend()
    plt.gca().xaxis.set_major_locator(MaxNLocator(integer=True))
    plt.tight_layout()
    FIGS_PATH.mkdir(exist_ok=True)
    plt.savefig(FIGS_PATH / f"classifier_loss_curves_{model_id}.pdf")
    plt.close()


def predict_occupancy(models, images, boxes):
    """Classify the crops at the (detector's) boxes; softmax outputs are averaged over models.
    Returns predicted labels (N,) and class probabilities (N, 4)."""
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
