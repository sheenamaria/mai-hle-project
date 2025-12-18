from torch.utils.data import DataLoader
import torch

from src.models.task_1.frozen_transformer import FrozenTransformerTokenClassifier
from src.models.task_2.mask_rewrite import MaskRewriteGenerator

from src.trainer import train_model, get_best_hyperparams
from src.evaluate import evaluate_task_1, evaluate_task_2, evaluate_task_1_on_val
from src.config import MODEL_DIR


def perform_task_1(config, strategy, train_loader, val_loader, test_loader):

    # ---------------- HPO ----------------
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

    # ---------------- Final training ----------------
    model = get_task_1_model(
        strategy,
        pos_weight=best_params.get("pos_weight", 1.0),
    )

    model = train_model(
        model,
        train_loader=train_loader,
        val_loader=val_loader,
        epochs=10,
        lr=best_params["lr"],
        weight_decay=best_params.get("weight_decay", 0.0),
    )

    # ---------------- Save model ----------------
    model_dir = MODEL_DIR / f"exp_{config['id']}"
    model_dir.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), model_dir / "model.pt")

    # ---------------- Final test evaluation ----------------
    evaluate_task_1(model, test_loader, config["id"])


def perform_task_2(
    config, strategy, train_loader, val_loader, test_loader, best_exp_config
):
    # Load best task 1 model and weights
    task1_model = get_trained_task_1_model(best_exp_config)
    print("Loaded best model for task 1")

    # Make offensive token predictions
    predictions = predict_word_labels(task1_model, test_loader)

    generator = get_task_2_model(strategy)

    outputs = []

    for item in predictions:
        rewritten = generator.generate(item["tokens"], item["pred_labels"])

        outputs.append(
            {
                "original": " ".join(item["tokens"]),
                "rewritten": rewritten,
            }
        )

    evaluate_task_2(outputs, config["id"])


def get_task_1_model(strategy, **model_kwargs):
    if strategy == "frozen_transformer":
        model = FrozenTransformerTokenClassifier(**model_kwargs)

    elif strategy == "":
        raise NotImplementedError("Not implemented yet")

    elif strategy == "":
        raise NotImplementedError("Not implemented yet")

    else:
        raise ValueError(f"Unknown Task 1 strategy: {strategy}")

    return model


def get_task_2_model(strategy):
    if strategy == "mask_rewrite":
        generator = MaskRewriteGenerator()

    elif strategy == "":
        raise NotImplementedError("Not implemented yet")

    elif strategy == "":
        raise NotImplementedError("Not implemented yet")

    else:
        raise ValueError(f"Unknown Task 2 strategy: {strategy}")

    return generator


def get_trained_task_1_model(best_exp_config):
    model = get_task_1_model(best_exp_config["strategy"])
    path = MODEL_DIR / f"exp_{best_exp_config['id']}" / "model.pt"
    model.load_state_dict(torch.load(path, map_location="cpu"))
    model.eval()
    return model


@torch.no_grad()
def predict_word_labels(model, dataloader, threshold=0.5):
    device = torch.device("mps" if torch.mps.is_available() else "cpu")
    model.to(device)
    model.eval()

    results = []

    for batch in dataloader:
        input_ids = batch["input_ids"].to(device)
        attention_mask = batch["attention_mask"].to(device)

        logits = model(input_ids, attention_mask)
        probs = torch.sigmoid(logits)
        preds = (probs >= threshold).long()

        for i in range(input_ids.size(0)):
            word_ids = batch["word_ids"][i]
            tokens = batch["tokens"][i]

            word_preds = [0] * len(tokens)
            seen_words = set()

            for j, word_id in enumerate(word_ids):
                if word_id is None or word_id in seen_words:
                    continue

                word_preds[word_id] = int(preds[i, j].item())
                seen_words.add(word_id)

            results.append(
                {
                    "tokens": tokens,
                    "pred_labels": word_preds,
                }
            )
    return results
