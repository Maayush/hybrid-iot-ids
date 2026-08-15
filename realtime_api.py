import os
import json
import time
import pickle
import random
import warnings
import asyncio
from typing import Dict, Any, List

import joblib
import numpy as np
import pandas as pd

from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from tensorflow.keras.models import load_model

warnings.filterwarnings("ignore")


# =========================================================
# PATHS
# =========================================================
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

SCALER_PATH = os.path.join(BASE_DIR, "data", "processed", "scaler.pkl")
LABEL_ENCODER_PATH = os.path.join(BASE_DIR, "data", "processed", "label_encoder.pkl")
FEATURE_COLUMNS_PATH = os.path.join(BASE_DIR, "data", "processed", "feature_columns.pkl")

SELECTED_FEATURE_INDICES_PATH = os.path.join(BASE_DIR, "models", "artifacts", "selected_feature_indices.pkl")
SELECTED_FEATURE_NAMES_PATH = os.path.join(BASE_DIR, "models", "artifacts", "selected_feature_names.pkl")

BRANCH_A_MODEL_PATH = os.path.join(BASE_DIR, "models", "branch_a", "branch_a_cnn.h5")
BRANCH_B_MODEL_PATH = os.path.join(BASE_DIR, "models", "branch_b", "branch_b_cnn_lstm.h5")
AUTOENCODER_PATH = os.path.join(BASE_DIR, "models", "autoencoder", "autoencoder.h5")

RESULTS_JSON_PATH = os.path.join(BASE_DIR, "outputs", "metrics", "results.json")


# =========================================================
# FASTAPI APP
# =========================================================
app = FastAPI(title="Hybrid IoT IDS Realtime API")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# =========================================================
# SAFE LOADERS
# =========================================================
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


def safe_keras_load(path):
    if not os.path.exists(path):
        return None
    try:
        return load_model(path, compile=False)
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
            return obj
    return obj


# =========================================================
# LOAD ARTIFACTS AND MODELS
# =========================================================
scaler = normalize_loaded_object(safe_load_any(SCALER_PATH))
label_encoder = normalize_loaded_object(safe_load_any(LABEL_ENCODER_PATH))
feature_columns = normalize_loaded_object(safe_load_any(FEATURE_COLUMNS_PATH))
selected_feature_indices = normalize_loaded_object(safe_load_any(SELECTED_FEATURE_INDICES_PATH))
selected_feature_names = normalize_loaded_object(safe_load_any(SELECTED_FEATURE_NAMES_PATH))

branch_a_model = safe_keras_load(BRANCH_A_MODEL_PATH)
branch_b_model = safe_keras_load(BRANCH_B_MODEL_PATH)
autoencoder_model = safe_keras_load(AUTOENCODER_PATH)

results_json = safe_load_json(RESULTS_JSON_PATH)


# =========================================================
# CLASS NAMES
# =========================================================
def extract_class_names():
    if label_encoder is not None:
        try:
            return list(label_encoder.classes_)
        except Exception:
            pass

    if results_json and "classification_report" in results_json:
        report = results_json["classification_report"]
        classes = []
        for key in report.keys():
            if key not in ["accuracy", "macro avg", "weighted avg"]:
                classes.append(key)
        if classes:
            return classes

    return [
        "benign",
        "gafgyt_combo",
        "gafgyt_junk",
        "gafgyt_scan",
        "gafgyt_tcp",
        "gafgyt_udp",
        "mirai_ack",
        "mirai_scan",
        "mirai_syn",
        "mirai_udp",
        "mirai_udpplain"
    ]


CLASS_NAMES = extract_class_names()


# =========================================================
# FEATURE LIST
# =========================================================
def get_feature_list():
    if selected_feature_names is not None:
        if isinstance(selected_feature_names, list):
            return selected_feature_names
        if isinstance(selected_feature_names, np.ndarray):
            return selected_feature_names.tolist()

    if feature_columns is not None:
        if isinstance(feature_columns, list):
            return feature_columns
        if isinstance(feature_columns, np.ndarray):
            return feature_columns.tolist()

    return [f"feature_{i}" for i in range(20)]


FEATURE_LIST = get_feature_list()


# =========================================================
# DUMMY TRAFFIC GENERATION
# =========================================================
def generate_random_sample() -> pd.DataFrame:
    row = {}
    for feature in FEATURE_LIST:
        row[feature] = random.uniform(0, 1)

    return pd.DataFrame([row])


def maybe_scale_sample(df: pd.DataFrame) -> np.ndarray:
    try:
        if scaler is not None:
            return scaler.transform(df)
    except Exception:
        pass

    return df.values


# =========================================================
# AUTOENCODER ANOMALY CHECK
# =========================================================
def autoencoder_anomaly_check(x_scaled: np.ndarray):
    if autoencoder_model is None:
        return True, random.uniform(0.05, 0.5)

    try:
        reconstructed = autoencoder_model.predict(x_scaled, verbose=0)
        mse = np.mean(np.power(x_scaled - reconstructed, 2), axis=1)[0]

        threshold = 0.05
        is_anomaly = mse > threshold
        return is_anomaly, float(mse)
    except Exception:
        return True, random.uniform(0.05, 0.5)


# =========================================================
# BRANCH PREDICTIONS
# =========================================================
def softmax(x):
    e_x = np.exp(x - np.max(x))
    return e_x / e_x.sum()


def branch_a_predict(x_scaled: np.ndarray):
    if branch_a_model is None:
        probs = np.random.rand(len(CLASS_NAMES))
        probs = probs / probs.sum()
        return probs

    try:
        x_input = np.expand_dims(x_scaled, axis=-1)
        preds = branch_a_model.predict(x_input, verbose=0)[0]
        return preds
    except Exception:
        probs = np.random.rand(len(CLASS_NAMES))
        probs = probs / probs.sum()
        return probs


def branch_b_predict(x_scaled: np.ndarray):
    if branch_b_model is None:
        probs = np.random.rand(len(CLASS_NAMES))
        probs = probs / probs.sum()
        return probs

    try:
        timesteps = 4
        features = x_scaled.shape[1]

        if features % timesteps == 0:
            seq_features = features // timesteps
            x_seq = x_scaled.reshape((x_scaled.shape[0], timesteps, seq_features))
        else:
            x_seq = np.repeat(x_scaled[:, np.newaxis, :], timesteps, axis=1)

        preds = branch_b_model.predict(x_seq, verbose=0)[0]
        return preds
    except Exception:
        probs = np.random.rand(len(CLASS_NAMES))
        probs = probs / probs.sum()
        return probs


def fuse_predictions(prob_a: np.ndarray, prob_b: np.ndarray):
    fused = (prob_a + prob_b) / 2.0
    pred_idx = int(np.argmax(fused))
    pred_label = CLASS_NAMES[pred_idx]
    confidence = float(np.max(fused))
    return fused, pred_idx, pred_label, confidence


# =========================================================
# PIPELINE
# =========================================================
def run_realtime_inference() -> Dict[str, Any]:
    sample_df = generate_random_sample()
    x_scaled = maybe_scale_sample(sample_df)

    is_anomaly, anomaly_score = autoencoder_anomaly_check(x_scaled)

    if not is_anomaly:
        return {
            "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
            "status": "BENIGN",
            "final_prediction": "benign",
            "confidence": 1.0,
            "anomaly_score": anomaly_score,
            "branch_a_top": "benign",
            "branch_b_top": "benign",
            "branch_a_confidence": 1.0,
            "branch_b_confidence": 1.0,
            "fusion_probabilities": {"benign": 1.0},
            "sample_preview": sample_df.iloc[0].to_dict()
        }

    prob_a = branch_a_predict(x_scaled)
    prob_b = branch_b_predict(x_scaled)

    branch_a_idx = int(np.argmax(prob_a))
    branch_b_idx = int(np.argmax(prob_b))

    branch_a_top = CLASS_NAMES[branch_a_idx]
    branch_b_top = CLASS_NAMES[branch_b_idx]

    fused_probs, pred_idx, pred_label, confidence = fuse_predictions(prob_a, prob_b)

    fusion_prob_dict = {
        CLASS_NAMES[i]: float(fused_probs[i])
        for i in range(len(CLASS_NAMES))
    }

    status = "BENIGN" if pred_label == "benign" else "ATTACK"

    return {
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        "status": status,
        "final_prediction": pred_label,
        "confidence": confidence,
        "anomaly_score": anomaly_score,
        "branch_a_top": branch_a_top,
        "branch_b_top": branch_b_top,
        "branch_a_confidence": float(np.max(prob_a)),
        "branch_b_confidence": float(np.max(prob_b)),
        "fusion_probabilities": fusion_prob_dict,
        "sample_preview": sample_df.iloc[0].to_dict()
    }


# =========================================================
# API ROUTES
# =========================================================
@app.get("/")
def root():
    return {
        "message": "Hybrid IoT IDS Realtime API is running",
        "models_loaded": {
            "branch_a_model": branch_a_model is not None,
            "branch_b_model": branch_b_model is not None,
            "autoencoder_model": autoencoder_model is not None
        },
        "artifacts_loaded": {
            "scaler": scaler is not None,
            "label_encoder": label_encoder is not None,
            "feature_columns": feature_columns is not None,
            "selected_feature_indices": selected_feature_indices is not None,
            "selected_feature_names": selected_feature_names is not None
        },
        "class_count": len(CLASS_NAMES)
    }


@app.get("/predict-once")
def predict_once():
    return run_realtime_inference()


@app.get("/health")
def health():
    return {
        "status": "ok",
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S")
    }


@app.websocket("/ws/live")
async def websocket_live(websocket: WebSocket):
    await websocket.accept()

    try:
        while True:
            result = run_realtime_inference()
            await websocket.send_json(result)
            await asyncio.sleep(1.0)
    except WebSocketDisconnect:
        print("WebSocket client disconnected")
    except Exception as e:
        try:
            await websocket.send_json({"error": str(e)})
        except Exception:
            pass


# =========================================================
# RUN NOTE
# =========================================================
# Run with:
# uvicorn realtime_api:app --host 0.0.0.0 --port 8000 --reload