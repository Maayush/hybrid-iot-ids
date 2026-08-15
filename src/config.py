import os

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_PATH = os.path.join(BASE_DIR, "data", "raw", "Danmini_Doorbell_combined.csv")
PROCESSED_DIR = os.path.join(BASE_DIR, "data", "processed")
MODEL_DIR = os.path.join(BASE_DIR, "models")
OUTPUT_DIR = os.path.join(BASE_DIR, "outputs")

RANDOM_STATE = 42
TEST_SIZE = 0.2
TARGET_COLUMN = "label"
TOP_K_FEATURES = 50

AUTOENCODER_EPOCHS = 20
BRANCH_A_EPOCHS = 15
BRANCH_B_EPOCHS = 15
BATCH_SIZE = 64