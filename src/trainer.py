import torch
from itertools import product
import math
from src.config import RESULTS_DIR
import json


def train_model(
    model,
    train_loader,
    val_loader,
    epochs,
    lr,
    weight_decay,
):
    device = torch.device("mps" if torch.mps.is_available() else "cpu")
    model.to(device)

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=lr,
        weight_decay=weight_decay,
    )

    for epoch in range(epochs):
        model.train()
        for batch in train_loader:
            optimizer.zero_grad()

            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            labels = batch["labels"].to(device)

            logits = model(input_ids, attention_mask)
            loss = model.compute_loss(logits, labels, attention_mask)

            loss.backward()
            optimizer.step()

    return model


def get_best_hyperparams(
    exp_id,
    strategy,
    param_grid,
    train_loader,
    val_loader,
    model_factory,
    train_fn,
    eval_fn,
    search_epochs=5,
):
    best_score = math.inf
    best_params = None

    all_results = []

    keys, values = zip(*param_grid.items())
    for combo in product(*values):
        params = dict(zip(keys, combo))

        model = model_factory(
            strategy,
            pos_weight=params.get("pos_weight", 1.0),
        )

        model = train_fn(
            model,
            train_loader,
            val_loader,
            epochs=search_epochs,
            lr=params["lr"],
            weight_decay=params.get("weight_decay", 0.0),
        )

        val_score = eval_fn(model, val_loader)

        # Store result
        result = {
            "params": params,
            "val_score": val_score,
        }
        all_results.append(result)

        if val_score < best_score:
            best_score = val_score
            best_params = params

    # -------- Save validation results --------
    results_dir = RESULTS_DIR / "task_1" / f"exp_{exp_id}" / "val"
    results_dir.mkdir(parents=True, exist_ok=True)

    metrics_path = results_dir / "metrics.json"
    with open(metrics_path, "w") as f:
        json.dump(
            {
                "best_params": best_params,
                "best_val_score": best_score,
                "all_results": all_results,
            },
            f,
            indent=2,
        )

    return best_params
