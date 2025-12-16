from pathlib import Path

# ------------------------------------------------------------
# DIRECTORIES
# ------------------------------------------------------------
PROJECT_DIR = Path(__file__).parent.parent

DATA_DIR = PROJECT_DIR / "data"
RAW_DATA_DIR = DATA_DIR / "raw"

RESULTS_DIR = PROJECT_DIR / "results"
PLOTS_DIR = PROJECT_DIR / "plots"

MODEL_DIR = PROJECT_DIR / "models"

# ------------------------------------------------------------
# EXPERIMENT CONFIGS
# ------------------------------------------------------------

experiments_task_1 = {
    0: {
        "id": 0,
        "preprocessing": None,
        "strategy": "frozen_transformer",
        "param_grid": {"lr": [1e-4], "optimizer": ["adam"]},
        "postprocessing": None,
    },
    1: {
        "id": 1,
        "preprocessing": None,
        "strategy": "frozen_transformer",
        "param_grid": {"lr": [1e-4], "optimizer": ["adam"]},
        "postprocessing": None,
    },
    2: {
        "id": 2,
        "preprocessing": None,
        "strategy": "frozen_transformer",
        "param_grid": {"lr": [5e-4], "optimizer": ["adam"]},
        "postprocessing": None,
    },
}


experiments_task_2 = {
    0: {"id": 0, "preprocessing": "standard", "strategy": "mask_rewrite"}
}
