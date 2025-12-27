import json

from src.preprocess import load_data
from src.tasks import perform_task_1, perform_task_2
from src.config import RESULTS_DIR, experiments_task_1, experiments_task_2


def run_pipeline():
    # -----------------------------
    # Task 1: Token-level detection
    # -----------------------------

    # for exp_id, exp_config in experiments_task_1.items():
    #     strategy = exp_config["strategy"]
    #     ng_keep_prob = exp_config["ng_keep_prob"]

    #     print(f"Running Task 1 experiment {exp_id} with config: {exp_config}")

    #     data_loaders = load_data(
    #         strategy=strategy,
    #         ng_keep_prob=ng_keep_prob,
    #     )

    #     perform_task_1(
    #         config=exp_config,
    #         strategy=strategy,
    #         train_loader=data_loaders["train"],
    #         val_loader=data_loaders["val"],
    #         test_loader=data_loaders["test"],
    #     )

    # -----------------------------
    # Select best Task 1 experiment
    # -----------------------------

    best_exp_id, best_exp_config = find_best_task_1_experiment()
    print(f"Best Task 1 exp {best_exp_id}: {best_exp_config}")

    best_exp_threshold = get_best_threshold(best_exp_id)

    # Reload data with best Task 1 configuration
    data_loaders = load_data(
        strategy=best_exp_config["strategy"],
        ng_keep_prob=best_exp_config["ng_keep_prob"],
    )

    train_loader = data_loaders["train"]
    val_loader = data_loaders["val"]
    test_loader = data_loaders["test"]

    # -----------------------------
    # Task 2: Token replacement
    # -----------------------------

    for exp_id, exp_config in experiments_task_2.items():
        perform_task_2(
            config=exp_config,
            strategy=exp_config["strategy"],
            train_loader=train_loader,
            val_loader=val_loader,
            test_loader=test_loader,
            best_exp_config=best_exp_config,
            best_exp_threshold=best_exp_threshold,
        )


def find_best_task_1_experiment():
    task_dir = RESULTS_DIR / "task_1"

    best_exp_id = None
    best_f1 = -1.0

    for exp_id, config in experiments_task_1.items():
        exp_dir = task_dir / f"exp_{exp_id}"
        metrics_path = exp_dir / "metrics.json"

        if not metrics_path.exists():
            continue

        with metrics_path.open("r", encoding="utf-8") as f:
            metrics = json.load(f)

        # Handle nested or flat metric format
        if "token_level" in metrics:
            f1 = metrics["token_level"]["f1"]
        else:
            f1 = metrics["f1"]

        if f1 > best_f1:
            best_f1 = f1
            best_exp_id = exp_id

    if best_exp_id is None:
        raise RuntimeError("No valid Task 1 experiments found")

    return best_exp_id, experiments_task_1[best_exp_id]


def get_best_threshold(exp_id):
    threshold_file = RESULTS_DIR / "task_1" / f"exp_{exp_id}" / "threshold.txt"

    best_threshold = None
    best_f1 = -1.0

    with threshold_file.open("r", encoding="utf-8") as f:
        for line in f:
            # line format: threshold=0.25 | val hard F1=0.3824
            left, right = line.strip().split("|")
            threshold = float(left.split("=")[1])
            f1 = float(right.split("=")[1])

            if f1 > best_f1:
                best_f1 = f1
                best_threshold = threshold

    return best_threshold
