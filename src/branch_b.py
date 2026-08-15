import os
import numpy as np
from tensorflow.keras.models import Model
from tensorflow.keras.layers import Input, Conv1D, MaxPooling1D, LSTM, Dense, Dropout
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.utils import to_categorical

from config import MODEL_DIR, BRANCH_B_EPOCHS, BATCH_SIZE

def reshape_for_sequence(X):
    return X.reshape((X.shape[0], X.shape[1], 1))

def build_cnn_lstm(input_shape, n_classes):
    inp = Input(shape=input_shape)
    x = Conv1D(64, 3, activation="relu", padding="same")(inp)
    x = MaxPooling1D(2)(x)
    x = LSTM(64)(x)
    x = Dense(64, activation="relu")(x)
    x = Dropout(0.3)(x)
    out = Dense(n_classes, activation="softmax")(x)

    model = Model(inp, out)
    model.compile(optimizer=Adam(1e-3), loss="categorical_crossentropy", metrics=["accuracy"])
    return model

def train_branch_b(X_train, y_train, X_test, n_classes):
    X_train_seq = reshape_for_sequence(X_train)
    X_test_seq = reshape_for_sequence(X_test)

    y_train_cat = to_categorical(y_train, num_classes=n_classes)

    model = build_cnn_lstm((X_train.shape[1], 1), n_classes)
    model.fit(
        X_train_seq, y_train_cat,
        epochs=BRANCH_B_EPOCHS,
        batch_size=BATCH_SIZE,
        validation_split=0.2,
        verbose=1
    )

    os.makedirs(os.path.join(MODEL_DIR, "branch_b"), exist_ok=True)
    model.save(os.path.join(MODEL_DIR, "branch_b", "branch_b_cnn_lstm.h5"))

    probs = model.predict(X_test_seq, verbose=0)
    return probs