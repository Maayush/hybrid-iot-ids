import time
import random
from pathlib import Path

import pandas as pd
import requests

# ================== CONFIG ==================
THINGSPEAK_WRITE_API_KEY = "M4CCEVV8GRYURYB0"
CSV_PATH = "C:/hybrid_iot_ids/data/raw/Danmini_Doorbell_combined.csv"   # e.g. "data/preprocessed_n_baiot.csv"
DELAY_SECONDS = 20                        # seconds between updates
LOOP_FOREVER = True
RANDOM_SEED = 42
# ============================================

TS_WRITE_URL = "https://api.thingspeak.com/update.json"

random.seed(RANDOM_SEED)


def load_csv(csv_path: str) -> pd.DataFrame:
    path = Path(csv_path)
    if not path.exists():
        raise FileNotFoundError(f"CSV not found: {csv_path}")

    # Read with low_memory=False to avoid mixed-type chunking issues
    df = pd.read_csv(path, low_memory=False)

    # Convert all columns to numeric where possible; non-numeric -> NaN
    for col in df.columns:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    # Drop columns that are completely NaN (no numeric info at all)
    df = df.dropna(axis=1, how="all")

    if df.empty:
        raise ValueError("CSV is empty or all values became NaN after numeric conversion")

    return df


def pick_numeric_columns(df: pd.DataFrame, limit: int = 8):
    # After conversion, this should find your numeric feature columns
    numeric_cols = df.select_dtypes(include=["number"]).columns.tolist()
    if len(numeric_cols) < 1:
        raise ValueError("No numeric columns found in CSV after conversion")
    # Just take the first 'limit' numeric columns
    return numeric_cols[:limit]


def build_payload_from_row(row: pd.Series, numeric_cols):
    payload = {"api_key": THINGSPEAK_WRITE_API_KEY}
    # Map up to 8 numeric columns to ThingSpeak field1..field8
    for i in range(8):
        col = numeric_cols[i] if i < len(numeric_cols) else None
        val = 0 if col is None else row[col]
        try:
            val = float(val)
        except Exception:
            val = 0.0
        payload[f"field{i + 1}"] = round(val, 6)
    return payload


def send_to_thingspeak(payload: dict):
    r = requests.post(TS_WRITE_URL, data=payload, timeout=20)
    r.raise_for_status()
    return r.json()


def main():
    df = load_csv(CSV_PATH)
    numeric_cols = pick_numeric_columns(df, limit=8)

    print("Using numeric columns:", numeric_cols)
    print(df[numeric_cols].head())

    while True:
        # sample one random row
        sampled_row = df.sample(n=1).iloc[0]
        payload = build_payload_from_row(sampled_row, numeric_cols)
        response = send_to_thingspeak(payload)

        preview = {k: payload[k] for k in payload if k.startswith("field")}
        print("Published row ->", preview, "Response ->", response)

        if not LOOP_FOREVER:
            break

        time.sleep(DELAY_SECONDS)


if __name__ == "__main__":
    main()