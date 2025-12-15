from src.preprocess import preprocess


def run_pipeline(config):
    # Preprocessing and creating data loaders
    data_loaders = preprocess(strategy=config["preprocessing"])
    train_loader = data_loaders["train"]
    val_loader = data_loaders["val"]
    test_loader = data_loaders["val"]

    # Task 1: Determine offensive tokens

    # Task 2: Generate new tokens to replace the offensive tokens
