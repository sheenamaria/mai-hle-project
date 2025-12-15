from src.preprocess import preprocess
from src.tasks import perform_task_1, perform_task_2


def run_pipeline(config):
    # Preprocessing and creating data loaders
    data_loaders = preprocess(strategy=config["preprocessing"])
    train_loader = data_loaders["train"]  # 448 pairs
    val_loader = data_loaders["val"]  # 128 pairs
    test_loader = data_loaders["test"]  # 65 pairs

    # Task 1: Determine offensive tokens

    perform_task_1(
        config=config,
        strategy=config["approach_1"],
        train_loader=train_loader,
        val_loader=val_loader,
        test_loader=test_loader,
    )

    # Task 2: Generate new tokens to replace the offensive tokens

    # perform_task_2(strategy=config["approach_2"])
