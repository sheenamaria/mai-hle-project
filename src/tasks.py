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


# =====================================================
# Task 1
# =====================================================


def perform_task_1(
    config,
    strategy,
    train_loader,
    val_loader,
    test_loader,
):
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

    # Threshold selection
    thresholds = [
        0.25,
        0.30,
        0.35,
        0.40,
        0.45,
        0.50,
        0.55,
        0.60,
        0.65,
        0.70,
    ]

    best_threshold = None
    best_f1 = -1.0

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

    print(f"\nChosen threshold: {best_threshold} " f"(val hard F1={best_f1:.4f})")

    with threshold_file.open("w") as f:
        for line in threshold_lines:
            f.write(line + "\n")

    # Save model
    model_dir = MODEL_DIR / f"exp_{exp_id}"
    model_dir.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), model_dir / "model.pt")

    # Final evaluation (Task 1)
    evaluate_task_1(
        model,
        test_loader,
        exp_id,
        best_params["aggregation"],
        best_threshold,
    )


# =====================================================
# Task 2
# =====================================================


def perform_task_2(
    config,
    strategy,
    train_loader,
    val_loader,
    test_loader,
    best_exp_config,
    best_exp_threshold,
):
    # Load best Task 1 model
    task1_model = get_trained_task_1_model(best_exp_config)
    print("Loaded best model for Task 1")

    # Predict offensive tokens
    predictions = predict_word_labels(
        task1_model, test_loader, threshold=best_exp_threshold
    )

    # Optional preprocessing
    perform_task_2_preprocessing(
        config["preprocessing"],
        predictions,
    )

    # Generate rewrites
    generator = get_task_2_model(strategy)
    outputs = []

    for item in predictions:
        rewritten = generator.generate(
            item["tokens"],
            item["pred_labels"],
        )

        outputs.append(
            {
                "original": " ".join(item["tokens"]),
                "rewritten": rewritten,
                "original_tokens": item["tokens"],
                "pred_labels": item["pred_labels"],
            }
        )

    # Optional postprocessing
    perform_task_2_postprocessing(
        config["postprocessing"],
        outputs,
    )

    # Evaluation (Task 2)
    # evaluate_task_2(
    #     outputs,
    #     config["id"],
    # )
    evaluate_task_2(
        outputs=outputs,
        exp_id=config["id"],
        task1_model=task1_model,
        task1_strategy=best_exp_config["strategy"],
        task1_threshold=best_exp_threshold)