import os
import joblib
import numpy as np

from sklearn.ensemble import RandomForestClassifier
from config import MODEL_DIR, TOP_K_FEATURES, RANDOM_STATE

def select_top_features(X_train, y_train, X_test, feature_names):
    rf = RandomForestClassifier(
        n_estimators=100,
        random_state=RANDOM_STATE,
        n_jobs=-1
    )
    rf.fit(X_train, y_train)

    importances = rf.feature_importances_
    indices = np.argsort(importances)[::-1][:TOP_K_FEATURES]

    selected_features = [feature_names[i] for i in indices]

    X_train_sel = X_train[:, indices]
    X_test_sel = X_test[:, indices]

    os.makedirs(os.path.join(MODEL_DIR, "artifacts"), exist_ok=True)
    joblib.dump(indices, os.path.join(MODEL_DIR, "artifacts", "selected_feature_indices.pkl"))
    joblib.dump(selected_features, os.path.join(MODEL_DIR, "artifacts", "selected_feature_names.pkl"))

    return X_train_sel, X_test_sel, indices, selected_features