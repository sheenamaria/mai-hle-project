from pathlib import Path

# ------------------------------------------------------------
# DIRECTORIES
# ------------------------------------------------------------

PROJECT_DIR = Path(__file__).parent.parent

DATA_DIR = PROJECT_DIR / "data"
RAW_DATA_DIR = DATA_DIR / "raw"

RESULTS_DIR = PROJECT_DIR / "results"
RESULTS_DIR_TASK_1 = RESULTS_DIR / "task_1"
RESULTS_DIR_TASK_2 = RESULTS_DIR / "task_2"

PLOTS_DIR = PROJECT_DIR / "plots"

MODEL_DIR = PROJECT_DIR / "models"

# ------------------------------------------------------------
# EXPERIMENT CONFIGS
# ------------------------------------------------------------

experiments_task_1 = {
    0: {
        "id": 0,
        "strategy": "bert-base-uncased",
        "ng_keep_prob": 0.9,
        "param_grid": {
            "unfreeze_layers": [5, 6, 7],
            "lr": [5e-6, 1e-5],
            "aggregation": ["first", "max_prob"],
        },
    },
    1: {
        "id": 1,
        "strategy": "bert-base-uncased",
        "ng_keep_prob": 0.4,
        "param_grid": {
            "unfreeze_layers": [5, 6, 7],
            "lr": [5e-6, 1e-5],
            "aggregation": ["first", "max_prob"],
        },
    },
    2: {
        "id": 2,
        "strategy": "bert-base-uncased",
        "ng_keep_prob": 0.5,
        "param_grid": {
            "unfreeze_layers": [5, 6, 7],
            "lr": [5e-6, 1e-5],
            "aggregation": ["first", "max_prob"],
        },
    },
    3: {
        "id": 3,
        "strategy": "bert-base-uncased",
        "ng_keep_prob": 0.6,
        "param_grid": {
            "unfreeze_layers": [5, 6, 7],
            "lr": [5e-6, 1e-5],
            "aggregation": ["first", "max_prob"],
        },
    },
    4: {
        "id": 4,
        "strategy": "unitary/toxic-bert",
        "ng_keep_prob": 0.3,
        "param_grid": {
            "unfreeze_layers": [5, 6, 7],
            "lr": [5e-6, 1e-5],
            "aggregation": ["first", "max_prob"],
        },
    },
    5: {
        "id": 5,
        "strategy": "unitary/toxic-bert",
        "ng_keep_prob": 0.4,
        "param_grid": {
            "unfreeze_layers": [5, 6, 7],
            "lr": [5e-6, 1e-5],
            "aggregation": ["first", "max_prob"],
        },
    },
    6: {
        "id": 6,
        "strategy": "unitary/toxic-bert",
        "ng_keep_prob": 0.5,
        "param_grid": {
            "unfreeze_layers": [5, 6, 7],
            "lr": [5e-6, 1e-5],
            "aggregation": ["first", "max_prob"],
        },
    },
    7: {
        "id": 7,
        "strategy": "unitary/toxic-bert",
        "ng_keep_prob": 0.6,
        "param_grid": {
            "unfreeze_layers": [5, 6, 7],
            "lr": [5e-6, 1e-5],
            "aggregation": ["first", "max_prob"],
        },
    },
    8: {
        "id": 8,
        "strategy": "GroNLP/hatebert",
        "ng_keep_prob": 0.3,
        "param_grid": {
            "unfreeze_layers": [5, 6, 7],
            "lr": [5e-6, 1e-5],
            "aggregation": ["first", "max_prob"],
        },
    },
    9: {
        "id": 9,
        "strategy": "GroNLP/hatebert",
        "ng_keep_prob": 0.4,
        "param_grid": {
            "unfreeze_layers": [5, 6, 7],
            "lr": [5e-6, 1e-5],
            "aggregation": ["first", "max_prob"],
        },
    },
    10: {
        "id": 10,
        "strategy": "GroNLP/hatebert",
        "ng_keep_prob": 0.5,
        "param_grid": {
            "unfreeze_layers": [5, 6, 7],
            "lr": [5e-6, 1e-5],
            "aggregation": ["first", "max_prob"],
        },
    },
    11: {
        "id": 11,
        "strategy": "GroNLP/hatebert",
        "ng_keep_prob": 0.6,
        "param_grid": {
            "unfreeze_layers": [5, 6, 7],
            "lr": [5e-6, 1e-5],
            "aggregation": ["first", "max_prob"],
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
        "strategy": "bert_mlm_rewrite",
        "postprocessing": None,
    },
    2: {
        "id": 2,
        "preprocessing": None,
        "strategy": "bert_mlm_rewrite2",
        "postprocessing": None,
    },
    3: {
        "id": 3,
        "preprocessing": None,
        "strategy": "hate_bert_mlm_rewrite",
        "postprocessing": None,
    },
    4: {
        "id": 4,
        "preprocessing": None,
        "strategy": "mask_rewrite",
        "postprocessing": "strip</s>",
    },
}