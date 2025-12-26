import torch

from src.trainer import train_model, get_best_hyperparams
from src.evaluate import (
    evaluate_task_1,
    evaluate_task_2,
    evaluate_task_1_on_val,
    evaluate_task_1_on_val_hard,
)
from src.task_helpers import (
    get_task_1_model,
    get_trained_task_1_model,
    get_task_2_model,
    predict_word_labels,
    perform_task_2_preprocessing,
    perform_task_2_postprocessing,
)
from src.config import MODEL_DIR, RESULTS_DIR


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
        unfreeze_layers=best_params["unfreeze_layers"],
    )

    model = train_model(
        model,
        train_loader=train_loader,
        val_loader=val_loader,
        epochs=10,
        lr=best_params["lr"],
    )

    thresholds = [0.25, 0.3, 0.35, 0.4, 0.45, 0.5, 0.55, 0.6, 0.65, 0.7]

    best_threshold = None
    best_f1 = -1

    # Prepare results directory
    exp_id = config["id"]
    results_dir = RESULTS_DIR / "task_1" / f"exp_{exp_id}"
    results_dir.mkdir(parents=True, exist_ok=True)
    threshold_file = results_dir / "threshold.txt"

    threshold_lines = []

    for t in thresholds:
        f1 = evaluate_task_1_on_val_hard(
            model,
            val_loader,
            aggregation=best_params["aggregation"],
            threshold=t,
        )

        line = f"threshold={t:.2f} | val hard F1={f1:.4f}"
        print(line)
        threshold_lines.append(line)

        if f1 > best_f1:
            best_f1 = f1
            best_threshold = t

    print(f"\nChosen threshold: {best_threshold} (val hard F1={best_f1:.4f})")

    # Write threshold results to file
    with open(threshold_file, "w") as f:
        for line in threshold_lines:
            f.write(line + "\n")

    # Save model
    model_dir = MODEL_DIR / f"exp_{exp_id}"
    model_dir.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), model_dir / "model.pt")

    # Evaluation task 1
    evaluate_task_1(
        model,
        test_loader,
        exp_id,
        best_params["aggregation"],
        best_threshold,
    )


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
