import json
import torch
from sklearn.metrics import (
    precision_recall_fscore_support,
    accuracy_score,
    confusion_matrix,
)
from difflib import SequenceMatcher

from src.config import RESULTS_DIR


@torch.no_grad()
def evaluate_task_1(model, test_loader, exp_id: int):

    device = torch.device("mps" if torch.mps.is_available() else "cpu")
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

    # Metrics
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

    # Save results
    output_dir = RESULTS_DIR / "task_1" / f"exp_{str(exp_id)}"
    output_dir.mkdir(parents=True, exist_ok=True)

    output_path = output_dir / "metrics.json"
    with output_path.open("w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)

    print(f"[Task 1] Evaluation results saved to {output_path}")

    return metrics


def evaluate_task_1_on_val(model, val_loader):
    device = next(model.parameters()).device
    model.eval()

    total_loss = 0.0
    num_batches = 0

    with torch.no_grad():
        for batch in val_loader:
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            labels = batch["labels"].to(device)

            logits = model(input_ids, attention_mask)
            loss = model.compute_loss(logits, labels, attention_mask)

            total_loss += loss.item()
            num_batches += 1

    return total_loss / num_batches


def evaluate_task_2(outputs, exp_id: int):
    num_examples = len(outputs)

    changed_ratios = []
    length_ratios = []
    empty_outputs = 0

    for item in outputs:
        original = item["original"].strip()
        rewritten = item["rewritten"].strip()

        if not rewritten:
            empty_outputs += 1
            continue

        # Token-level change ratio
        orig_tokens = original.split()
        rew_tokens = rewritten.split()

        matcher = SequenceMatcher(None, orig_tokens, rew_tokens)
        similarity = matcher.ratio()
        change_ratio = 1.0 - similarity

        changed_ratios.append(change_ratio)

        # Length ratio
        if len(orig_tokens) > 0:
            length_ratios.append(len(rew_tokens) / len(orig_tokens))

    metrics = {
        "counts": {
            "num_examples": num_examples,
            "empty_outputs": empty_outputs,
        },
        "change_metrics": {
            "avg_change_ratio": (
                sum(changed_ratios) / len(changed_ratios) if changed_ratios else 0.0
            ),
            "min_change_ratio": min(changed_ratios) if changed_ratios else 0.0,
            "max_change_ratio": max(changed_ratios) if changed_ratios else 0.0,
        },
        "length_metrics": {
            "avg_length_ratio": (
                sum(length_ratios) / len(length_ratios) if length_ratios else 0.0
            ),
            "min_length_ratio": min(length_ratios) if length_ratios else 0.0,
            "max_length_ratio": max(length_ratios) if length_ratios else 0.0,
        },
    }

    # Save results
    output_dir = RESULTS_DIR / "task_2" / f"exp_{str(exp_id)}"
    output_dir.mkdir(parents=True, exist_ok=True)

    metrics_path = output_dir / "metrics.json"
    with metrics_path.open("w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)

    # Save rewrites for inspection
    rewrites_path = output_dir / "rewrites.txt"
    with rewrites_path.open("w", encoding="utf-8") as f:
        for i, item in enumerate(outputs):
            original = item["original"].strip()
            rewritten = item["rewritten"].strip()

            f.write(f"===== EXAMPLE {i} =====\n")
            f.write("ORIGINAL:\n")
            f.write(original + "\n\n")
            f.write("REWRITTEN:\n")
            f.write(rewritten if rewritten else "[EMPTY OUTPUT]")
            f.write("\n\n")

    print(f"[Task 2] Evaluation metrics saved to {metrics_path}")
    print(f"[Task 2] Rewrites saved to {rewrites_path}")

    return metrics
