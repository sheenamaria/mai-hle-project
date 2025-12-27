import json
import torch
from difflib import SequenceMatcher
from sklearn.metrics import (
    precision_recall_fscore_support,
    accuracy_score,
    confusion_matrix,
    f1_score,
)

from src.config import RESULTS_DIR


# =====================================================
# Task 1 Evaluation
# =====================================================


@torch.no_grad()
def evaluate_task_1(
    model,
    test_loader,
    exp_id: int,
    aggregation="first",
    threshold=0.5,
):
    device = torch.device("mps" if torch.mps.is_available() else "cpu")
    model.to(device)
    model.eval()

    token_preds = []
    token_labels = []
    sentence_records = []

    for batch in test_loader:
        input_ids = batch["input_ids"].to(device)
        attention_mask = batch["attention_mask"].to(device)
        labels = batch["labels"].to(device)
        batch_word_ids = batch["word_ids"]

        probs = torch.sigmoid(model(input_ids, attention_mask))

        for i in range(input_ids.size(0)):
            word_ids = batch_word_ids[i]

            word_probs = {}
            word_gt_soft = {}

            for j, word_id in enumerate(word_ids):
                if word_id is None:
                    continue

                word_probs.setdefault(word_id, []).append(probs[i, j].item())

                if labels[i, j] != -100:
                    word_gt_soft.setdefault(word_id, []).append(labels[i, j].item())

            if not word_gt_soft:
                continue

            sent_gt_soft, sent_gt_hard = [], []
            sent_pred_soft, sent_pred_hard = [], []

            for w in sorted(word_gt_soft):
                gt_soft = sum(word_gt_soft[w]) / len(word_gt_soft[w])
                gt_hard = int(gt_soft > 0.5)

                pred_prob = aggregate_word_prob(word_probs[w], aggregation=aggregation)
                pred_hard = int(pred_prob >= threshold)

                sent_gt_soft.append(gt_soft)
                sent_gt_hard.append(gt_hard)
                sent_pred_soft.append(pred_prob)
                sent_pred_hard.append(pred_hard)

                token_labels.append(gt_hard)
                token_preds.append(pred_hard)

            sentence_records.append(
                {
                    "annotator_preds_not_thresholded": sent_gt_soft,
                    "annotator_preds_thresholded": sent_gt_hard,
                    "threshold": threshold,
                    "model_preds_not_thresholded": sent_pred_soft,
                    "model_preds_thresholded": sent_pred_hard,
                }
            )

    # Token-level metrics
    precision, recall, f1, _ = precision_recall_fscore_support(
        token_labels, token_preds, average="binary", zero_division=0
    )
    accuracy = accuracy_score(token_labels, token_preds)
    tn, fp, fn, tp = confusion_matrix(token_labels, token_preds, labels=[0, 1]).ravel()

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

    output_dir = RESULTS_DIR / "task_1" / f"exp_{exp_id}"
    output_dir.mkdir(parents=True, exist_ok=True)

    with (output_dir / "metrics.json").open("w") as f:
        json.dump(metrics, f, indent=2)

    with (output_dir / "true_pred.json").open("w") as f:
        json.dump(sentence_records, f, indent=2)

    print(f"[Task 1] Metrics + predictions saved to {output_dir}")
    return metrics


# Validation (soft + hard)
@torch.no_grad()
def evaluate_task_1_on_val(model, val_loader, aggregation="first"):
    device = next(model.parameters()).device
    model.eval()

    token_true, token_pred = [], []

    for batch in val_loader:
        input_ids = batch["input_ids"].to(device)
        labels = batch["labels"].to(device)
        word_ids_batch = batch["word_ids"]

        probs = torch.sigmoid(model(input_ids, batch["attention_mask"].to(device)))

        for i in range(input_ids.size(0)):
            word_probs, word_true = {}, {}

            for j, word_id in enumerate(word_ids_batch[i]):
                if word_id is None:
                    continue

                word_probs.setdefault(word_id, []).append(probs[i, j].item())
                if labels[i, j] != -100:
                    word_true[word_id] = labels[i, j].item()

            for w, true_label in word_true.items():
                pred_prob = aggregate_word_prob(word_probs[w], aggregation=aggregation)
                token_true.append(true_label)
                token_pred.append(pred_prob)

    return soft_f1(token_true, token_pred)


@torch.no_grad()
def evaluate_task_1_on_val_hard(model, val_loader, aggregation="first", threshold=0.5):
    device = next(model.parameters()).device
    model.eval()

    token_true, token_pred = [], []

    for batch in val_loader:
        input_ids = batch["input_ids"].to(device)
        labels = batch["labels"].to(device)
        word_ids_batch = batch["word_ids"]

        probs = torch.sigmoid(model(input_ids, batch["attention_mask"].to(device)))

        for i in range(input_ids.size(0)):
            word_probs, word_true = {}, {}

            for j, word_id in enumerate(word_ids_batch[i]):
                if word_id is None:
                    continue

                word_probs.setdefault(word_id, []).append(probs[i, j].item())
                if labels[i, j] != -100:
                    word_true[word_id] = int(labels[i, j].item() > 0.5)

            for w, true_label in word_true.items():
                pred_prob = aggregate_word_prob(word_probs[w], aggregation=aggregation)
                token_true.append(true_label)
                token_pred.append(int(pred_prob >= threshold))

    return f1_score(token_true, token_pred, zero_division=0)


# Aggregation + Soft F1
def aggregate_word_prob(probs, aggregation="first"):
    if aggregation == "first":
        return probs[0]
    elif aggregation == "max_prob":
        return max(probs)
    elif aggregation == "mean_prob":
        return sum(probs) / len(probs)
    else:
        raise ValueError(f"Unknown aggregation strategy: {aggregation}")


def soft_f1(y_true, y_pred, eps=1e-8):
    y_true = torch.tensor(y_true, dtype=torch.float)
    y_pred = torch.tensor(y_pred, dtype=torch.float)

    tp = (y_true * y_pred).sum()
    fp = ((1 - y_true) * y_pred).sum()
    fn = (y_true * (1 - y_pred)).sum()

    precision = tp / (tp + fp + eps)
    recall = tp / (tp + fn + eps)

    return (2 * precision * recall / (precision + recall + eps)).item()


# =====================================================
# Task 2 Evaluation
# =====================================================


def evaluate_task_2(outputs, exp_id: int):
    changed_ratios, length_ratios = [], []
    empty_outputs = 0

    for item in outputs:
        original = item["original"].strip()
        rewritten = item["rewritten"].strip()

        if not rewritten:
            empty_outputs += 1
            continue

        matcher = SequenceMatcher(None, original.split(), rewritten.split())
        changed_ratios.append(1.0 - matcher.ratio())

        if original:
            length_ratios.append(len(rewritten.split()) / len(original.split()))

    metrics = {
        "counts": {
            "num_examples": len(outputs),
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

    output_dir = RESULTS_DIR / "task_2" / f"exp_{exp_id}"
    output_dir.mkdir(parents=True, exist_ok=True)

    with (output_dir / "metrics.json").open("w") as f:
        json.dump(metrics, f, indent=2)

    with (output_dir / "rewrites.txt").open("w") as f:
        for i, item in enumerate(outputs):
            f.write(f"===== EXAMPLE {i} =====\n")
            f.write("ORIGINAL:\n" + item["original"].strip() + "\n\n")
            f.write(
                "REWRITTEN:\n"
                + (item["rewritten"].strip() or "[EMPTY OUTPUT]")
                + "\n\n"
            )

    print(f"[Task 2] Metrics saved to {output_dir}")
    return metrics
