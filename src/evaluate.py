import json
import torch
from sklearn.metrics import (
    precision_recall_fscore_support,
    accuracy_score,
    confusion_matrix,
    f1_score,
)
from difflib import SequenceMatcher

from src.config import RESULTS_DIR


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

    all_preds = []
    all_labels = []

    for batch in test_loader:
        input_ids = batch["input_ids"].to(device)
        attention_mask = batch["attention_mask"].to(device)
        labels = batch["labels"].to(device)

        logits = model(input_ids, attention_mask)
        probs = torch.sigmoid(logits)

        batch_word_ids = batch["word_ids"]

        for i in range(input_ids.size(0)):
            word_ids = batch_word_ids[i]

            word_probs = {}
            word_true = {}

            for j, word_id in enumerate(word_ids):
                if word_id is None:
                    continue

                word_probs.setdefault(word_id, []).append(probs[i, j].item())

                if labels[i, j] != -100:
                    word_true[word_id] = int(labels[i, j].item())

            for w in word_true:
                agg_prob = aggregate_word_prob(
                    word_probs[w],
                    threshold,
                    aggregation,
                )
                pred_label = int(agg_prob >= threshold)

                all_labels.append(word_true[w])
                all_preds.append(pred_label)

    precision, recall, f1, _ = precision_recall_fscore_support(
        all_labels,
        all_preds,
        average="binary",
        zero_division=0,
    )

    accuracy = accuracy_score(all_labels, all_preds)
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

    output_dir = RESULTS_DIR / "task_1" / f"exp_{str(exp_id)}"
    output_dir.mkdir(parents=True, exist_ok=True)

    with (output_dir / "metrics.json").open("w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)

    print(f"[Task 1] Evaluation results saved to {output_dir}")

    return metrics


@torch.no_grad()
def evaluate_task_1_on_val(
    model,
    val_loader,
    aggregation="first",
    threshold=0.5,
):
    device = next(model.parameters()).device
    model.eval()

    all_true = []
    all_pred = []

    for batch in val_loader:
        input_ids = batch["input_ids"].to(device)
        attention_mask = batch["attention_mask"].to(device)
        labels = batch["labels"].to(device)

        logits = model(input_ids, attention_mask)
        probs = torch.sigmoid(logits)

        for i in range(input_ids.size(0)):
            word_ids = batch["word_ids"][i]

            word_probs = {}
            word_true = {}

            for j, word_id in enumerate(word_ids):
                if word_id is None:
                    continue

                word_probs.setdefault(word_id, []).append(probs[i, j].item())

                if labels[i, j] != -100:
                    word_true[word_id] = int(labels[i, j].item())

            for w in word_true:
                agg_prob = aggregate_word_prob(
                    word_probs[w],
                    threshold,
                    aggregation,
                )
                pred_label = int(agg_prob >= threshold)

                all_true.append(word_true[w])
                all_pred.append(pred_label)

    return f1_score(all_true, all_pred, zero_division=0)


def aggregate_word_prob(probs, threshold, aggregation):
    if aggregation == "first":
        return probs[0]

    elif aggregation == "or":
        return 1.0 if any(p >= threshold for p in probs) else 0.0

    elif aggregation == "max_prob":
        return max(probs)

    elif aggregation == "mean_prob":
        return sum(probs) / len(probs)

    else:
        raise ValueError(f"Unknown aggregation strategy: {aggregation}")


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
