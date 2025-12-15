from torch.utils.data import DataLoader

from src.models.frozen_transformer import FrozenTransformerTokenClassifier
from src.trainer import train_model
from src.evaluate import evaluate_task_1


def perform_task_1(config, strategy, train_loader, val_loader, test_loader):
    if strategy == "frozen_transformer":
        model = FrozenTransformerTokenClassifier()

    elif strategy == "bilstm_crf":
        raise NotImplementedError("BiLSTM+CRF not implemented yet")

    elif strategy == "llm_prompt":
        raise NotImplementedError("LLM prompting not implemented yet")

    else:
        raise ValueError(f"Unknown Task 1 strategy: {strategy}")

    train_model(model, train_loader, val_loader)
    evaluate_task_1(model, test_loader, config["id"])


def perform_task_2(config, strategy, train_loader, val_loader, test_loader):
    pass
