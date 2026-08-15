import os
import json
import pickle
import random
import joblib
import numpy as np
import pandas as pd


BASE_DIR = os.path.dirname(os.path.abspath(__file__))

SCALER_PATH = os.path.join(BASE_DIR, "data", "processed", "scaler.pkl")
LABEL_ENCODER_PATH = os.path.join(BASE_DIR, "data", "processed", "label_encoder.pkl")
FEATURE_COLUMNS_PATH = os.path.join(BASE_DIR, "data", "processed", "feature_columns.pkl")
RESULTS_JSON_PATH = os.path.join(BASE_DIR, "outputs", "metrics", "results.json")


def safe_load_any(path):
    if not os.path.exists(path):
        return None

    try:
        with open(path, "rb") as f:
            return pickle.load(f)
    except Exception:
        pass

    try:
        return joblib.load(path)
    except Exception:
        pass

    try:
        return np.load(path, allow_pickle=True)
    except Exception:
        pass

    return None


def safe_load_json(path):
    if not os.path.exists(path):
        return None
    try:
        with open(path, "r") as f:
            return json.load(f)
    except Exception:
        return None


def normalize_loaded_object(obj):
    if obj is None:
        return None
    if isinstance(obj, np.ndarray):
        try:
            if obj.shape == ():
                return obj.item()
        except Exception:
            pass
    return obj


class IoTTrafficGenerator:
    def __init__(self):
        self.scaler = normalize_loaded_object(safe_load_any(SCALER_PATH))
        self.label_encoder = normalize_loaded_object(safe_load_any(LABEL_ENCODER_PATH))
        self.feature_columns = normalize_loaded_object(safe_load_any(FEATURE_COLUMNS_PATH))
        self.results_json = safe_load_json(RESULTS_JSON_PATH)

        self.class_names = self._extract_class_names()

        if self.feature_columns is None:
            self.feature_columns = [f"feature_{i}" for i in range(20)]

        if isinstance(self.feature_columns, np.ndarray):
            self.feature_columns = self.feature_columns.tolist()

        if not isinstance(self.feature_columns, list):
            self.feature_columns = list(self.feature_columns)

    def _extract_class_names(self):
        if self.label_encoder is not None:
            try:
                return list(self.label_encoder.classes_)
            except Exception:
                pass

        if self.results_json and "classification_report" in self.results_json:
            report = self.results_json["classification_report"]
            classes = [k for k in report.keys() if k not in ["accuracy", "macro avg", "weighted avg"]]
            if classes:
                return classes

        return ["benign", "gafgyt_combo", "gafgyt_junk", "gafgyt_scan", "gafgyt_tcp",
                "gafgyt_udp", "mirai_ack", "mirai_scan", "mirai_syn", "mirai_udp"]

    def generate_raw_sample(self):
        values = np.random.rand(len(self.feature_columns))
        sample = dict(zip(self.feature_columns, values))
        return sample

    def generate_scaled_sample(self):
        sample = self.generate_raw_sample()
        df = pd.DataFrame([sample])

        if self.scaler is not None:
            try:
                scaled = self.scaler.transform(df)
                return scaled[0], sample
            except Exception:
                return df.values[0], sample

        return df.values[0], sample

    def simulate_predictions(self):
        _, raw_sample = self.generate_scaled_sample()

        actual = random.choice(self.class_names)
        branch_a_pred = random.choice(self.class_names)
        branch_b_pred = random.choice(self.class_names)

        fusion_pred = actual if random.random() > 0.15 else random.choice(self.class_names)
        status = "BENIGN" if fusion_pred == "benign" else "ATTACK"

        return {
            "timestamp": pd.Timestamp.now().strftime("%Y-%m-%d %H:%M:%S"),
            "actual": actual,
            "branch_a": branch_a_pred,
            "branch_b": branch_b_pred,
            "fusion": fusion_pred,
            "status": status,
            "sample_preview": {k: round(v, 4) for k, v in list(raw_sample.items())[:5]}
        }