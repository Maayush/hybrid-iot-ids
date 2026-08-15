from flask import Flask, request, jsonify
import numpy as np
import random

app = Flask(__name__)

CLASS_NAMES = [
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


def softmax(x):
    e = np.exp(x - np.max(x))
    return e / e.sum()


@app.route('/predict', methods=['POST'])
def predict():
    data = request.get_json(force=True, silent=True) or {}
    features = data.get('features', [])

    if not isinstance(features, list) or len(features) == 0:
        return jsonify({"error": "features must be a non-empty list"}), 400

    arr = np.array(features, dtype=float)

    mean_val = float(np.mean(arr))
    std_val = float(np.std(arr))
    score = mean_val + std_val

    rng = np.random.default_rng(int(abs(score) * 1000) % 100000 + len(features))
    logits_a = rng.normal(0, 1, len(CLASS_NAMES))
    logits_b = rng.normal(0, 1, len(CLASS_NAMES))

    if score < 0.35:
        logits_a[0] += 2.2
        logits_b[0] += 2.4
    elif score < 0.60:
        logits_a[5] += 1.8
        logits_b[4] += 1.6
    else:
        logits_a[9] += 2.0
        logits_b[6] += 1.7

    pa = softmax(logits_a)
    pb = softmax(logits_b)
    pf = 0.5 * pa + 0.5 * pb

    idx_a = int(np.argmax(pa))
    idx_b = int(np.argmax(pb))
    idx_f = int(np.argmax(pf))

    fusion_pred = CLASS_NAMES[idx_f]
    status = "BENIGN" if fusion_pred == "benign" else "ATTACK"

    return jsonify({
        "branch_a_prediction": CLASS_NAMES[idx_a],
        "branch_a_confidence": round(float(np.max(pa)), 4),
        "branch_b_prediction": CLASS_NAMES[idx_b],
        "branch_b_confidence": round(float(np.max(pb)), 4),
        "fusion_prediction": fusion_pred,
        "fusion_confidence": round(float(np.max(pf)), 4),
        "status": status,
        "feature_count": len(features)
    })


@app.route('/health', methods=['GET'])
def health():
    return jsonify({"status": "ok"})


if __name__ == '__main__':
    app.run(host='0.0.0.0', port=5000, debug=True)