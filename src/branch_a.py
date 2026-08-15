import os
import numpy as np
from tensorflow.keras.models import Model
from tensorflow.keras.layers import Input, Conv1D, MaxPooling1D, Flatten, Dense, Dropout
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.utils import to_categorical
from sklearn.ensemble import RandomForestClassifier
from sklearn.tree import DecisionTreeClassifier

from config import MODEL_DIR, BRANCH_A_EPOCHS, BATCH_SIZE, RANDOM_STATE

def reshape_for_cnn(X):
    return X.reshape((X.shape[0], X.shape[1], 1))

def build_branch_a_cnn(input_shape, n_classes):
    inp = Input(shape=input_shape)
    x = Conv1D(64, 3, activation="relu", padding="same")(inp)
    x = MaxPooling1D(2)(x)
    x = Conv1D(128, 3, activation="relu", padding="same")(x)
    x = MaxPooling1D(2)(x)
    x = Flatten()(x)
    x = Dense(128, activation="relu")(x)
    x = Dropout(0.3)(x)
    out = Dense(n_classes, activation="softmax")(x)

    model = Model(inp, out)
    model.compile(optimizer=Adam(1e-3), loss="categorical_crossentropy", metrics=["accuracy"])

    feature_extractor = Model(inp, x)
    return model, feature_extractor

def train_branch_a(X_train, y_train, X_test, n_classes):
    X_train_cnn = reshape_for_cnn(X_train)
    X_test_cnn = reshape_for_cnn(X_test)

    y_train_cat = to_categorical(y_train, num_classes=n_classes)

    cnn_model, feature_extractor = build_branch_a_cnn((X_train.shape[1], 1), n_classes)
    cnn_model.fit(
        X_train_cnn, y_train_cat,
        epochs=BRANCH_A_EPOCHS,
        batch_size=BATCH_SIZE,
        validation_split=0.2,
        verbose=1
    )

    os.makedirs(os.path.join(MODEL_DIR, "branch_a"), exist_ok=True)
    cnn_model.save(os.path.join(MODEL_DIR, "branch_a", "branch_a_cnn.h5"))

    train_features = feature_extractor.predict(X_train_cnn, verbose=0)
    test_features = feature_extractor.predict(X_test_cnn, verbose=0)

    rf = RandomForestClassifier(n_estimators=100, random_state=RANDOM_STATE, n_jobs=-1)
    dt = DecisionTreeClassifier(random_state=RANDOM_STATE)

    rf.fit(train_features, y_train)
    dt.fit(train_features, y_train)

    rf_probs = rf.predict_proba(test_features)
    dt_probs = dt.predict_proba(test_features)

    branch_a_probs = (rf_probs + dt_probs) / 2.0
    return branch_a_probs