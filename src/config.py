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
        "strategy": "bert-base-uncased",
        "ng_keep_prob": 0.2,
        "param_grid": {
            "unfreeze_layers": [5],
            "lr": [1e-5],
            "aggregation": ["max_prob"],
        },
    },
    # 1: {
    #     "id": 1,
    #     "strategy": "bert-base-uncased",
    #     "ng_keep_prob": 0.1,
    #     "param_grid": {
    #         "unfreeze_layers": [3, 4, 5],
    #         "lr": [5e-6, 1e-5],
    #         "aggregation": ["first", "max_prob"],
    #     },
    # },
    # 2: {
    #     "id": 2,
    #     "strategy": "bert-base-uncased",
    #     "ng_keep_prob": 0.25,
    #     "param_grid": {
    #         "unfreeze_layers": [3, 4, 5],
    #         "lr": [5e-6, 1e-5],
    #         "aggregation": ["first", "max_prob"],
    #     },
    # },
    # 3: {
    #     "id": 3,
    #     "strategy": "bert-base-uncased",
    #     "ng_keep_prob": 0.3,
    #     "param_grid": {
    #         "unfreeze_layers": [3, 4, 5],
    #         "lr": [5e-6, 1e-5],
    #         "aggregation": ["first", "max_prob"],
    #     },
    # },
    # 4: {
    #     "id": 4,
    #     "strategy": "bert-base-uncased",
    #     "ng_keep_prob": 1,
    #     "param_grid": {
    #         "unfreeze_layers": [3, 4, 5],
    #         "lr": [5e-6, 1e-5],
    #         "aggregation": ["first", "max_prob"],
    #     },
    # },
    # 1: {
    #     "id": 1,
    #     "strategy": "unitary/toxic-bert",
    #     "ng_keep_prob": 0.1,
    #     "param_grid": {
    #         "unfreeze_layers": [4],  # [3, 4, 5],
    #         "lr": [1e-5],  # [5e-6, 1e-5],
    #         "aggregation": ["first"],  # ["first", "max_prob"],
    #     },
    # },
    # 2: {
    #     "id": 2,
    #     "strategy": "GroNLP/hatebert",
    #     "ng_keep_prob": 0.05,
    #     "param_grid": {
    #         "unfreeze_layers": [4],  # [3, 4, 5],
    #         "lr": [1e-5],  # [5e-6, 1e-5],
    #         "aggregation": ["first"],  # ["first", "max_prob"],
    #     },
    # },
}

experiments_task_2 = {
    0: {
        "id": 0,
        "preprocessing": None,
        "strategy": "mask_rewrite",
        "postprocessing": None,
    },
    # 1: {
    #     "id": 1,
    #     "preprocessing": None,
    #     "strategy": "mask_rewrite",
    #     "postprocessing": "strip</s>",
    # },
    # TODO define more task 2 experiments, like this:
    #    2: {
    #     "id": 2,                                                          # give it an id
    #     "preprocessing": None,                                            # define the preprocessing strategy (None means there is no model specific preprocessing required)
    #     "strategy": "MODEL",                                              # define the text generation model
    #     "postprocessing": None,                                           # define the postprocessing strategy (None means there is no model specific postprocessing required) e.g. stripping </s>
    # },
}
