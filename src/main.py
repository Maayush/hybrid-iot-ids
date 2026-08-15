import joblib
from data_preprocessing import run_preprocessing
from feature_selection import select_top_features
from autoencoder_model import train_autoencoder, filter_anomalies
from branch_a import train_branch_a
from branch_b import train_branch_b
from fusion import average_fusion, get_predictions
from evaluate import evaluate_model
from config import PROCESSED_DIR

def main():
    X_train, X_test, y_train, y_test, feature_names = run_preprocessing()

    X_train_sel, X_test_sel, _, selected_names = select_top_features(
        X_train, y_train, X_test, feature_names
    )

    label_encoder = joblib.load(f"{PROCESSED_DIR}/label_encoder.pkl")
    class_names = list(label_encoder.classes_)
    n_classes = len(class_names)

    autoencoder, threshold = train_autoencoder(X_train_sel, y_train)

    train_mask, _ = filter_anomalies(autoencoder, X_train_sel, threshold)
    test_mask, _ = filter_anomalies(autoencoder, X_test_sel, threshold)

    X_train_anom = X_train_sel[train_mask]
    y_train_anom = y_train[train_mask]

    X_test_anom = X_test_sel[test_mask]
    y_test_anom = y_test[test_mask]

    if len(X_test_anom) == 0 or len(X_train_anom) == 0:
        print("No anomalous samples found after autoencoder filtering. Try lowering threshold.")
        return

    branch_a_probs = train_branch_a(X_train_anom, y_train_anom, X_test_anom, n_classes)
    branch_b_probs = train_branch_b(X_train_anom, y_train_anom, X_test_anom, n_classes)

    fused_probs = average_fusion(branch_a_probs, branch_b_probs)
    y_pred = get_predictions(fused_probs)

    metrics = evaluate_model(y_test_anom, y_pred, class_names)
    print(metrics)

if __name__ == "__main__":
    main()