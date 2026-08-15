import os
import numpy as np
from tensorflow.keras.models import Model
from tensorflow.keras.layers import Input, Dense
from tensorflow.keras.callbacks import EarlyStopping
from tensorflow.keras.optimizers import Adam

from config import MODEL_DIR, AUTOENCODER_EPOCHS, BATCH_SIZE

def build_autoencoder(input_dim):
    inp = Input(shape=(input_dim,))
    x = Dense(128, activation="relu")(inp)
    x = Dense(64, activation="relu")(x)
    latent = Dense(32, activation="relu")(x)

    x = Dense(64, activation="relu")(latent)
    x = Dense(128, activation="relu")(x)
    out = Dense(input_dim, activation="sigmoid")(x)

    autoencoder = Model(inp, out)
    autoencoder.compile(optimizer=Adam(1e-3), loss="mse")
    return autoencoder

def train_autoencoder(X_train, y_train):
    normal_class = 0
    X_benign = X_train[y_train == normal_class]

    autoencoder = build_autoencoder(X_train.shape[1])

    es = EarlyStopping(monitor="val_loss", patience=3, restore_best_weights=True)

    autoencoder.fit(
        X_benign, X_benign,
        validation_split=0.2,
        epochs=AUTOENCODER_EPOCHS,
        batch_size=BATCH_SIZE,
        shuffle=True,
        callbacks=[es],
        verbose=1
    )

    os.makedirs(os.path.join(MODEL_DIR, "autoencoder"), exist_ok=True)
    autoencoder.save(os.path.join(MODEL_DIR, "autoencoder", "autoencoder.h5"))

    recon = autoencoder.predict(X_benign, verbose=0)
    errors = np.mean(np.square(X_benign - recon), axis=1)
    threshold = np.percentile(errors, 95)

    return autoencoder, threshold

def filter_anomalies(autoencoder, X, threshold):
    recon = autoencoder.predict(X, verbose=0)
    errors = np.mean(np.square(X - recon), axis=1)
    anomaly_mask = errors > threshold
    return anomaly_mask, errors