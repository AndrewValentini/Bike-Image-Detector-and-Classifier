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

# repeating the same convolutional layer to allow for more learned nonlinearity 
def conv_block2(x, filters, kernel_size=(3, 3), pool = True):
    x = layers.Conv2D(filters, kernel_size, strides=1, padding="same", use_bias=False)(x)
    x = layers.BatchNormalization()(x)
    x = layers.Activation("relu")(x)
    # repeating because ...
    x = layers.Conv2D(filters, kernel_size, strides=1, padding="same", use_bias=False)(x)
    x = layers.BatchNormalization()(x)
    x = layers.Activation("relu")(x)
    # now pooling to drop the size 
    x = layers.MaxPooling2D((2, 2))(x)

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


def build_detector(img_size=224):
    inputs = keras.Input(shape=(img_size, img_size, 3))   # describes the shape, not the data
    # adding Gaussian noise to prevent overfitting of the training data
    x = layers.GaussianNoise(0.02)(inputs)
    x = conv_block1(x, filters=32)
    x = conv_block2(x, filters=64)
    x = conv_block3(x, filters=128)
    x = conv_block4(x, filters=256)
    x = conv_block4(x, filters=256)

    x = layers.Conv2D(64, (1, 1), activation="relu")(x)
    # flatten to run regression
    x = layers.Flatten()(x)
    x = layers.Dense(256, activation="relu")(x)
    x = layers.Dropout(0.3)(x)
    box = layers.Dense(4, activation="sigmoid", name="box")(x)


    return keras.Model(inputs, box, name="detector")


# training a single model 
# and model_id gives each ensemble member its own file name in the models folder
def train_detector(images, boxes, train_idx, val_idx, seed=SEED_NUM, epochs=60, batch_size=32, model_id=0):
    # setting the random seed
    keras.utils.set_random_seed(seed)
    model = build_detector(img_size=images.shape[1])
    model.compile(optimizer = keras.optimizers.Adam(learning_rate=1e-3), loss = "mse")
    callbacks = [
        keras.callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=5),
        keras.callbacks.EarlyStopping(monitor="val_loss", patience=12, restore_best_weights=True),
    ]
    history = model.fit(images[train_idx], boxes[train_idx], validation_data = (images[val_idx], boxes[val_idx]), epochs=epochs, batch_size=batch_size, callbacks=callbacks)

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