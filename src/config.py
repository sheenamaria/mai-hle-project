from pathlib import Path

# ------------------------------------------------------------
# DIRECTORIES
# ------------------------------------------------------------
PROJECT_DIR = Path(__file__).parent.parent

DATA_DIR = PROJECT_DIR / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
PREPROCESSED_DATA_DIR = DATA_DIR / "preprocessed"

RESULTS_DIR = PROJECT_DIR / "results"
PLOTS_DIR = PROJECT_DIR / "plots"
MODEL_DIR = PROJECT_DIR / "models"
TRAIN_ROOT = DATA_DIR / "ICIAR2018_BACH_Challenge"
TEST_ROOT = DATA_DIR / "ICIAR2018_BACH_Challenge_TestDataset"


# ------------------------------------------------------------
# EXPERIMENT CONFIGS
# ------------------------------------------------------------
experiments = {
    0: {"id": 0, "preprocessing": "standard", "approach_1": "frozen_transformer"}
}
