import json
import math
from itertools import product

import torch
from tqdm import tqdm

from src.config import RESULTS_DIR


# Training
def train_model(
    model,
    train_loader,
    val_loader,
    epochs,
    lr,
):
    device = torch.device("mps" if torch.mps.is_available() else "cpu")
    model.to(device)

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=lr,
    )

    for epoch in range(epochs):
        model.train()
        epoch_loss = 0.0

        pbar = tqdm(
            train_loader,
            desc=f"[Train] Epoch {epoch + 1}/{epochs}",
            leave=False,
        )

        for step, batch in enumerate(pbar):
            optimizer.zero_grad()

            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            labels = batch["labels"].to(device)

            logits = model(input_ids, attention_mask)
            loss = model.compute_loss(
                logits,
                labels,
                attention_mask,
            )

            loss.backward()
            optimizer.step()

            epoch_loss += loss.item()

            pbar.set_postfix(
                {
                    "loss": f"{loss.item():.4f}",
                    "avg_loss": f"{epoch_loss / (step + 1):.4f}",
                }
            )

    return model


# Hyperparameter search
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
    best_score = -math.inf
    best_params = None

    keys, values = zip(*param_grid.items())
    combos = list(product(*values))
    total_runs = len(combos)

    all_results = []

    with tqdm(total=total_runs, desc="[HPO] Hyperparameter search") as pbar:
        for run_idx, combo in enumerate(combos, start=1):
            params = dict(zip(keys, combo))

            pbar.set_postfix(
                {
                    "run": f"{run_idx}/{total_runs}",
                    "lr": params["lr"],
                    "unfreeze": params["unfreeze_layers"],
                }
            )

            model = model_factory(
                strategy,
                unfreeze_layers=params["unfreeze_layers"],
            )

            model = train_fn(
                model,
                train_loader,
                val_loader,
                epochs=search_epochs,
                lr=params["lr"],
            )

            val_score = eval_fn(
                model,
                val_loader,
                aggregation=params["aggregation"],
            )

            all_results.append(
                {
                    "params": params,
                    "val_score": val_score,
                }
            )

            if val_score > best_score:
                best_score = val_score
                best_params = params
                pbar.set_description(f"[HPO] Best val_score={best_score:.4f}")

            pbar.update(1)

    # Save validation results
    results_dir = RESULTS_DIR / "task_1" / f"exp_{exp_id}" / "val"
    results_dir.mkdir(parents=True, exist_ok=True)

    metrics_path = results_dir / "metrics.json"
    with metrics_path.open("w") as f:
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
