import json
import torch
from sklearn.metrics import (
    precision_recall_fscore_support,
    accuracy_score,
    confusion_matrix,
)

from src.config import RESULTS_DIR


@torch.no_grad()
def evaluate_task_1(model, test_loader, exp_id: int):
    """
    Evaluate token-level binary classification.
    """

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)
    model.eval()

    all_preds = []
    all_labels = []

    for batch in test_loader:
        input_ids = batch["input_ids"].to(device)
        attention_mask = batch["attention_mask"].to(device)
        labels = batch["labels"].to(device)

        logits = model(input_ids, attention_mask)
        probs = torch.sigmoid(logits)

        preds = (probs >= 0.5).long()

        # Ignore padding & non-first subwords
        mask = labels != -100

        all_preds.extend(preds[mask].cpu().tolist())
        all_labels.extend(labels[mask].cpu().tolist())

    # --- Metrics ---
    precision, recall, f1, _ = precision_recall_fscore_support(
        all_labels,
        all_preds,
        average="binary",
        zero_division=0,
    )

    accuracy = accuracy_score(all_labels, all_preds)

    # Confusion matrix: [[tn, fp], [fn, tp]]
    tn, fp, fn, tp = confusion_matrix(all_labels, all_preds, labels=[0, 1]).ravel()

    metrics = {
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "accuracy": accuracy,
        "tp": int(tp),
        "fp": int(fp),
        "tn": int(tn),
        "fn": int(fn),
    }

    # --- Save results ---
    output_dir = RESULTS_DIR / "task_1" / f"exp_{str(exp_id)}"
    output_dir.mkdir(parents=True, exist_ok=True)

    output_path = output_dir / "metrics.json"
    with output_path.open("w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)

    print(f"[Task 1] Evaluation results saved to {output_path}")

    return metrics
