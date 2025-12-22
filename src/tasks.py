from torch.utils.data import DataLoader
import torch

from src.models.task_1.bert_base_uncased import FrozenBertBaseUncasedTokenClassifier
from src.models.task_2.mask_rewrite import MaskRewriteGenerator

from src.trainer import train_model, get_best_hyperparams
from src.evaluate import (
    evaluate_task_1,
    evaluate_task_2,
    evaluate_task_1_on_val,
)
from src.task_helpers import (
    get_task_1_model,
    get_trained_task_1_model,
    get_task_2_model,
    predict_word_labels,
    perform_task_2_preprocessing,
    perform_task_2_postprocessing,
)
from src.config import MODEL_DIR


def perform_task_1(config, strategy, train_loader, val_loader, test_loader):

    # Hyperparameter search
    best_params = get_best_hyperparams(
        exp_id=config["id"],
        strategy=strategy,
        param_grid=config["param_grid"],
        train_loader=train_loader,
        val_loader=val_loader,
        model_factory=get_task_1_model,
        train_fn=train_model,
        eval_fn=evaluate_task_1_on_val,
    )

    print(f"Best hyperparameters: {best_params}")

    # Final training
    model = get_task_1_model(
        strategy,
        pos_weight=best_params["pos_weight"],
        unfreeze_layers=best_params["unfreeze_layers"],
    )

    model = train_model(
        model,
        train_loader=train_loader,
        val_loader=val_loader,
        epochs=10,
        lr=best_params["lr"],
    )

    # Save model
    model_dir = MODEL_DIR / f"exp_{config['id']}"
    model_dir.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), model_dir / "model.pt")

    # Evaluation task 1
    evaluate_task_1(model, test_loader, config["id"], best_params["aggregation"])


def perform_task_2(
    config, strategy, train_loader, val_loader, test_loader, best_exp_config
):
    # Load best task 1 model and weights
    task1_model = get_trained_task_1_model(best_exp_config)
    print("Loaded best model for task 1")

    # Make offensive token predictions
    predictions = predict_word_labels(task1_model, test_loader)

    # Perform preprocessing (if needed)
    perform_task_2_preprocessing(config["preprocessing"], predictions)

    # Define generator
    generator = get_task_2_model(strategy)

    outputs = []

    # Impute offensive tokens with generated text
    for item in predictions:
        rewritten = generator.generate(item["tokens"], item["pred_labels"])

        outputs.append(
            {
                "original": " ".join(item["tokens"]),
                "rewritten": rewritten,
            }
        )

    # Perform postprocessing (if needed)
    perform_task_2_postprocessing(config["postprocessing"], outputs)

    # Evaluation task 2
    evaluate_task_2(outputs, config["id"])
