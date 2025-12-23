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

# When you run main.py all of the following experiments are executed -> If you want to avoid running an experiment simply comment it out.

experiments_task_1 = {
    0: {
        "id": 0,
        "strategy": "bert-base-uncased",
        "param_grid": {
            "lr": [1e-3],  # [1e-4, 3e-4, 1e-3]
            "pos_weight": [5.0],  # [1, 3, 5, 7]
            "unfreeze_layers": [1],  # [0, 1]
            "aggregation": ["max_prob"],  # ["first", "or", "max_prob", "mean_prob"]
        },
    },
    1: {
        "id": 1,
        "strategy": "unitary/toxic-bert",
        "param_grid": {
            "lr": [1e-3],  # [1e-4, 3e-4, 1e-3]
            "pos_weight": [5.0],  # [1, 3, 5, 7]
            "unfreeze_layers": [1],  # [0, 1],
            "aggregation": ["max_prob"],  # ["first", "or", "max_prob", "mean_prob"]
        },
    },
}

experiments_task_2 = {
    0: {
        "id": 0,
        "preprocessing": None,
        "strategy": "mask_rewrite",
        "postprocessing": None,
    },
    1: {
        "id": 1,
        "preprocessing": None,
        "strategy": "mask_rewrite",
        "postprocessing": "strip</s>",
    },
    # TODO define more task 2 experiments, like this:
    #    2: {
    #     "id": 2,                                                          # give it an id
    #     "preprocessing": None,                                            # define the preprocessing strategy (None means there is no model specific preprocessing required)
    #     "strategy": "MODEL",                                              # define the text generation model
    #     "postprocessing": None,                                           # define the postprocessing strategy (None means there is no model specific postprocessing required) e.g. stripping </s>
    # },
}
