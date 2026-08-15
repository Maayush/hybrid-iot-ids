import os
import pandas as pd

BASE_DATASET_DIR = r"C:/Users/aayus/Downloads/detection+of+iot+botnet+attacks+n+baiot (1)"
DEVICE_NAME = "Danmini_Doorbell"
OUTPUT_DIR = os.path.join("data", "raw")
OUTPUT_FILE = os.path.join(OUTPUT_DIR, f"{DEVICE_NAME}_combined.csv")


def read_csv_with_label(file_path, label, device_name):
    df = pd.read_csv(file_path, header=None)
    df["label"] = label
    df["device"] = device_name
    return df


def combine_device_dataset(base_dir, device_name):
    device_path = os.path.join(base_dir, device_name)

    benign_file = os.path.join(device_path, "benign_traffic.csv")
    gafgyt_dir = os.path.join(device_path, "gafgyt_attacks")
    mirai_dir = os.path.join(device_path, "mirai_attacks")

    all_dfs = []

    if os.path.exists(benign_file):
        all_dfs.append(read_csv_with_label(benign_file, "benign", device_name))

    if os.path.exists(gafgyt_dir):
        for fname in os.listdir(gafgyt_dir):
            if fname.endswith(".csv"):
                attack_name = os.path.splitext(fname)[0]
                label = f"gafgyt_{attack_name}"
                fpath = os.path.join(gafgyt_dir, fname)
                all_dfs.append(read_csv_with_label(fpath, label, device_name))

    if os.path.exists(mirai_dir):
        for fname in os.listdir(mirai_dir):
            if fname.endswith(".csv"):
                attack_name = os.path.splitext(fname)[0]
                label = f"mirai_{attack_name}"
                fpath = os.path.join(mirai_dir, fname)
                all_dfs.append(read_csv_with_label(fpath, label, device_name))

    if not all_dfs:
        raise ValueError("No CSV files found for the selected device.")

    combined_df = pd.concat(all_dfs, ignore_index=True)

    os.makedirs(OUTPUT_DIR, exist_ok=True)
    combined_df.to_csv(OUTPUT_FILE, index=False)

    print(f"Saved combined dataset to: {OUTPUT_FILE}")
    print("Shape:", combined_df.shape)
    print("Class distribution:")
    print(combined_df["label"].value_counts())

    return combined_df


if __name__ == "__main__":
    combine_device_dataset(BASE_DATASET_DIR, DEVICE_NAME)