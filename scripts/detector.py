import keras 
from keras import layers
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator

from common import SEED_NUM, MODELS_DIR, DATA_DIR, FIGS_PATH
from common import load_data, load_split



def conv_block1(x, filters, kernel_size=(3, 3)):
    x = layers.Conv2D(filters, kernel_size, strides=2, padding="same", use_bias=False)(x)
    x = layers.BatchNormalization()(x)
    x = layers.Activation("relu")(x)
    return x


# begin downsampling 
def conv_block3(x, filters, pool = True, spatial_dropout=0.1):
    x = layers.Conv2D(filters, (3, 3), padding="same", use_bias=False)(x)
    x = layers.BatchNormalization()(x)
    x = layers.Activation("relu")(x)
    # new 
    x = layers.Conv2D(filters, (3, 3), padding="same", use_bias=False)(x)
    x = layers.BatchNormalization()(x)
    x = layers.Activation("relu")(x)
    x = layers.MaxPooling2D((2, 2))(x)
    x = layers.SpatialDropout2D(spatial_dropout)(x)
    return x

def conv_block4(x, filters, pool = True, spatial_dropout=0.1):
    x = layers.Conv2D(filters, (3, 3), padding="same", use_bias=False)(x)
    x = layers.BatchNormalization()(x)
    x = layers.Activation("relu")(x)
    # new 
    x = layers.Conv2D(filters, (3, 3), padding="same", use_bias=False)(x)
    x = layers.BatchNormalization()(x)
    x = layers.Activation("relu")(x)
    x = layers.MaxPooling2D((2, 2))(x)
    x = layers.SpatialDropout2D(spatial_dropout)(x)
    return x


def build_detector(img_size=224, mean_box=None):
    inputs = keras.Input(shape=(img_size, img_size, 3))   # describes the shape, not the data
    # adding Gaussian noise to prevent overfitting of the training data
    x = layers.GaussianNoise(0.02)(inputs)
    x = conv_block1(x, filters=32)
    x = conv_block3(x, filters=128)
    x = conv_block4(x, filters=128)
    x = conv_block4(x, filters=128)

    x = layers.Conv2D(64, (1, 1), activation="relu")(x)
    # flatten to run regression
    x = layers.Flatten()(x)
    # BatchNorm after the wide Dense layer: Flatten feeds it ~12,500 inputs, so each Adam step can shift
    # its output by tens of units and blow up the box output; BN keeps that output at a normal scale
    x = layers.Dense(256, use_bias=False)(x)
    x = layers.BatchNormalization()(x)
    x = layers.Activation("relu")(x)
    x = layers.Dropout(0.3)(x)
    # LINEAR box output (no sigmoid): a sigmoid can saturate at 0 or 1, where its gradient vanishes and
    # training gets stuck (the flat runs in our experiments). A linear output always passes gradient.
    # Predictions are clipped to [0, 1] when used. The bias starts at the average training box.
    bias_init = keras.initializers.Constant(np.asarray(mean_box).tolist()) if mean_box is not None else "zeros"
    # tiny starting weights: the first predictions are the average box, with small gradients flowing from step one
    box = layers.Dense(4, name="box", bias_initializer=bias_init,
                       kernel_initializer=keras.initializers.RandomNormal(stddev=1e-3))(x)


    return keras.Model(inputs, box, name="detector")


# a run counts as stuck if it didn't clearly beat always predicting the average training box
STUCK_FRACTION = 0.9
MAX_ATTEMPTS = 3


# training a single model
# and model_id gives each ensemble member its own file name in the models folder
def train_detector(images, boxes, train_idx, val_idx, seed=SEED_NUM, epochs=60, batch_size=32, model_id=0):
    mean_box = boxes[train_idx].mean(axis=0)          # average training box, used to start the output layer
    # validation MSE of always predicting the average box; a useful model must beat this
    baseline = float(np.mean((boxes[val_idx] - mean_box) ** 2))
    print(f"Detector {model_id}: average-box baseline val_loss {baseline:.4f}")

    best = None                                       # (best val_loss, model, history) over all attempts
    for attempt in range(MAX_ATTEMPTS):
        # setting the random seed (a new one on each retry)
        keras.backend.clear_session()
        keras.utils.set_random_seed(seed + 100 * attempt)
        model = build_detector(img_size=images.shape[1], mean_box=mean_box)
        model.compile(optimizer=keras.optimizers.Adam(learning_rate=1e-3), loss="mse", jit_compile=False)
        callbacks = [
            keras.callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=5),
            # start_from_epoch: early stopping can't end a run during a slow start
            keras.callbacks.EarlyStopping(monitor="val_loss", patience=6, restore_best_weights=True,
                                          start_from_epoch=10),
        ]
        history = model.fit(images[train_idx], boxes[train_idx], validation_data = (images[val_idx], boxes[val_idx]), epochs=epochs, batch_size=batch_size, callbacks=callbacks, verbose=2)

        best_val = min(history.history["val_loss"])
        if best is None or best_val < best[0]:
            best = (best_val, model, history)
        if best_val < STUCK_FRACTION * baseline:
            break
        if attempt < MAX_ATTEMPTS - 1:
            print(f"Detector {model_id}: training got stuck (best val_loss {best_val:.4f} vs baseline {baseline:.4f}), "
                  f"retrying with a new seed (attempt {attempt + 2}/{MAX_ATTEMPTS})")

    best_val, model, history = best                   # keep the best attempt
    print(f"Detector {model_id}: best val_loss {best_val:.4f} after {attempt + 1} attempt(s)")

    MODELS_DIR.mkdir(exist_ok=True)
    model.save(MODELS_DIR / f'detector_{model_id}.keras')

    return model, history


# plotting each loss curve per model_id
def generate_loss_curve_plots(history, model_id=0):
    plt.figure(figsize=(6, 4))
    plt.plot(history.history["loss"], label="train")
    plt.plot(history.history["val_loss"], label="validation")
    plt.xlabel("epoch")
    plt.ylabel("MSE loss")
    plt.title(f"Detector {model_id} learning curves")               
    plt.legend()
    plt.gca().xaxis.set_major_locator(MaxNLocator(integer=True))
    plt.tight_layout()
    FIGS_PATH.mkdir(exist_ok=True)                                   
    plt.savefig(FIGS_PATH / f"loss_curves_{model_id}.pdf")          
    plt.close()


def main():

    images, boxes, labels = load_data(images = np.load(DATA_DIR/"data_train.npy"), boxes = pd.read_csv(DATA_DIR/'train_annotations.csv'))
    train_idx, val_idx = load_split()
    model, history = train_detector(images, boxes, train_idx, val_idx)
    generate_loss_curve_plots(history)


if __name__ == '__main__':
    main()