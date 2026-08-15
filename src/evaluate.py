import os
import json
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt

from sklearn.metrics import classification_report, confusion_matrix, accuracy_score, precision_recall_fscore_support
from config import OUTPUT_DIR

def evaluate_model(y_true, y_pred, class_names):
    os.makedirs(os.path.join(OUTPUT_DIR, "metrics"), exist_ok=True)
    os.makedirs(os.path.join(OUTPUT_DIR, "plots"), exist_ok=True)

    acc = accuracy_score(y_true, y_pred)
    precision, recall, f1, _ = precision_recall_fscore_support(y_true, y_pred, average="weighted")

    report = classification_report(y_true, y_pred, target_names=class_names, output_dict=True)
    metrics = {
        "accuracy": acc,
        "precision_weighted": precision,
        "recall_weighted": recall,
        "f1_weighted": f1,
        "classification_report": report
    }

    with open(os.path.join(OUTPUT_DIR, "metrics", "results.json"), "w") as f:
        json.dump(metrics, f, indent=4)

    cm = confusion_matrix(y_true, y_pred)
    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
                xticklabels=class_names, yticklabels=class_names)
    plt.xlabel("Predicted")
    plt.ylabel("Actual")
    plt.title("Confusion Matrix")
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, "plots", "confusion_matrix.png"))
    plt.close()

    return metrics