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

    token_preds = []
    token_labels = []

    sentence_records = []

    for batch in test_loader:
        input_ids = batch["input_ids"].to(device)
        attention_mask = batch["attention_mask"].to(device)
        labels = batch["labels"].to(device)
        batch_word_ids = batch["word_ids"]

        logits = model(input_ids, attention_mask)
        probs = torch.sigmoid(logits)

        batch_size = input_ids.size(0)

        for i in range(batch_size):
            word_ids = batch_word_ids[i]

            word_probs = {}
            word_true_soft = {}
            word_true_hard = {}

            for j, word_id in enumerate(word_ids):
                if word_id is None:
                    continue

                word_probs.setdefault(word_id, []).append(probs[i, j].item())

                if labels[i, j] != -100:
                    word_true_soft.setdefault(word_id, []).append(labels[i, j].item())

            if not word_true_soft:
                continue

            sent_gt_soft = []
            sent_gt_hard = []
            sent_pred_soft = []
            sent_pred_hard = []

            for w in sorted(word_true_soft.keys()):
                # ---- Ground truth
                gt_soft = float(sum(word_true_soft[w]) / len(word_true_soft[w]))
                gt_hard = int(gt_soft > 0.5)

                # ---- Model prediction
                pred_prob = aggregate_word_prob(
                    word_probs[w],
                    threshold=None,
                    aggregation=aggregation,
                )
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

    # ---- Token-level metrics ----
    precision, recall, f1, _ = precision_recall_fscore_support(
        token_labels,
        token_preds,
        average="binary",
        zero_division=0,
    )

    accuracy = accuracy_score(token_labels, token_preds)

    tn, fp, fn, tp = confusion_matrix(
        token_labels,
        token_preds,
        labels=[0, 1],
    ).ravel()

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

    with (output_dir / "true_pred.json").open("w", encoding="utf-8") as f:
        json.dump(sentence_records, f, indent=2)

    print(f"[Task 1] Metrics + predictions saved to {output_dir}")

    return metrics


@torch.no_grad()
def evaluate_task_1_on_val(
    model,
    val_loader,
    aggregation="first",
):
    device = next(model.parameters()).device
    model.eval()

    token_true = []
    token_pred = []

    for batch in val_loader:
        input_ids = batch["input_ids"].to(device)
        attention_mask = batch["attention_mask"].to(device)
        labels = batch["labels"].to(device)
        word_ids_batch = batch["word_ids"]

        logits = model(input_ids, attention_mask)
        probs = torch.sigmoid(logits)

        for i in range(input_ids.size(0)):
            word_ids = word_ids_batch[i]

            word_probs = {}
            word_true = {}

            for j, word_id in enumerate(word_ids):
                if word_id is None:
                    continue

                prob = probs[i, j].item()
                label = labels[i, j].item()

                word_probs.setdefault(word_id, []).append(prob)

                if label != -100:
                    word_true[word_id] = float(label)

            if not word_true:
                continue

            for w, true_label in word_true.items():
                pred_prob = aggregate_word_prob(
                    word_probs[w],
                    threshold=None,
                    aggregation=aggregation,
                )

                token_true.append(true_label)
                token_pred.append(pred_prob)

    token_f1 = soft_f1(token_true, token_pred)

    model.last_val_metrics = {
        "token_soft_f1": token_f1,
    }

    return token_f1


@torch.no_grad()
def evaluate_task_1_on_val_hard(
    model,
    val_loader,
    aggregation="first",
    threshold=0.5,
):
    device = next(model.parameters()).device
    model.eval()

    token_true = []
    token_pred = []

    for batch in val_loader:
        input_ids = batch["input_ids"].to(device)
        attention_mask = batch["attention_mask"].to(device)
        labels = batch["labels"].to(device)
        word_ids_batch = batch["word_ids"]

        logits = model(input_ids, attention_mask)
        probs = torch.sigmoid(logits)

        for i in range(input_ids.size(0)):
            word_ids = word_ids_batch[i]
            word_probs = {}
            word_true = {}

            for j, word_id in enumerate(word_ids):
                if word_id is None:
                    continue

                word_probs.setdefault(word_id, []).append(probs[i, j].item())

                if labels[i, j] != -100:
                    # hard ground truth for evaluation
                    word_true[word_id] = int(labels[i, j].item() > 0.5)

            if not word_true:
                continue

            for w, true_label in word_true.items():
                pred_prob = aggregate_word_prob(
                    word_probs[w],
                    threshold=None,
                    aggregation=aggregation,
                )

                token_true.append(true_label)
                token_pred.append(int(pred_prob >= threshold))

    from sklearn.metrics import f1_score

    return f1_score(token_true, token_pred, zero_division=0)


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


def soft_f1(y_true, y_pred, eps=1e-8):
    y_true = torch.tensor(y_true, dtype=torch.float)
    y_pred = torch.tensor(y_pred, dtype=torch.float)

    tp = (y_true * y_pred).sum()
    fp = ((1 - y_true) * y_pred).sum()
    fn = (y_true * (1 - y_pred)).sum()

    precision = tp / (tp + fp + eps)
    recall = tp / (tp + fn + eps)

    f1 = 2 * precision * recall / (precision + recall + eps)
    return f1.item()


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
