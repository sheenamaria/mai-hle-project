import json
import torch
from difflib import SequenceMatcher
from sklearn.metrics import (
    precision_recall_fscore_support,
    accuracy_score,
    confusion_matrix,
    f1_score,
)
from transformers import AutoTokenizer, AutoModelForSequenceClassification, AutoModelForCausalLM
import math
from src.config import RESULTS_DIR
from tqdm import tqdm
from sentence_transformers import SentenceTransformer, util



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
from tqdm import tqdm # Make sure tqdm is imported at the top
from sentence_transformers import SentenceTransformer, util # Make sure this is imported

@torch.no_grad()
def get_harmfulness_metrics(text, model, tokenizer, device, threshold):
    """
    OPTIMIZED FUNCTION: Runs the Task 1 model ONCE and returns both
    the max probability and the is_clean flag.
    """
    if not text:
        return 0.0, True # Return (max_prob, is_clean)

    inputs = tokenizer(text, return_tensors="pt", truncation=True, padding=True).to(device)
    
    # Explicitly pass arguments to avoid TypeError
    logits = model(input_ids=inputs['input_ids'], attention_mask=inputs['attention_mask'])
    probs = torch.sigmoid(logits)
    
    if probs.numel() > 0:
        max_prob = torch.max(probs).item()
        # Use .item() to get a boolean value from the tensor
        is_clean = not torch.any(probs >= threshold).item()
    else:
        max_prob = 0.0
        is_clean = True

    return max_prob, is_clean


def compute_toxicity(text, tokenizer, model, device):
    inputs = tokenizer(text, return_tensors="pt", truncation=True).to(device)
    with torch.no_grad():
        logits = model(**inputs).logits
        probs = torch.sigmoid(logits)
    return probs.mean().item()


def compute_perplexity(text, tokenizer, model, device):
    encodings = tokenizer(text, return_tensors="pt", truncation=True)
    input_ids = encodings.input_ids.to(device)
    with torch.no_grad():
        outputs = model(input_ids, labels=input_ids)
        loss = outputs.loss
    if loss is None or not torch.isfinite(loss):
        return float('inf')
    return math.exp(loss.item())


def evaluate_task_2(outputs, exp_id: int, task1_model, task1_strategy: str, task1_threshold: float):
    device = torch.device("mps" if torch.mps.is_available() else "cuda" if torch.cuda.is_available() else "cpu")

    # -------- Load models ONCE --------
    print("Loading evaluation models...")
    tox_tokenizer = AutoTokenizer.from_pretrained("unitary/toxic-bert")
    tox_model = AutoModelForSequenceClassification.from_pretrained("unitary/toxic-bert").to(device)
    tox_model.eval()

    ppl_tokenizer = AutoTokenizer.from_pretrained("gpt2")
    ppl_model = AutoModelForCausalLM.from_pretrained("gpt2").to(device)
    ppl_model.eval()

    task1_tokenizer = AutoTokenizer.from_pretrained(task1_strategy)
    task1_model.to(device)
    task1_model.eval()
    
    sim_model = SentenceTransformer('all-MiniLM-L6-v2').to(device)
    print("All evaluation models loaded.")
    
    # -------- Prepare sentences for batch processing --------
    original_sentences = [item["original"].strip() for item in outputs]
    rewritten_sentences = [item["rewritten"].strip() or "" for item in outputs]

    # -------- BATCH CALCULATE EXPENSIVE METRICS --------
    print("Calculating metrics in batches (this may take a moment)...")
    print("  - Batch encoding for semantic similarity...")
    all_original_embeddings = sim_model.encode(original_sentences, convert_to_tensor=True, show_progress_bar=True)
    all_rewritten_embeddings = sim_model.encode(rewritten_sentences, convert_to_tensor=True, show_progress_bar=True)
    all_semantic_similarities = util.pytorch_cos_sim(all_original_embeddings, all_rewritten_embeddings).diag().tolist()
    print("  - Encoding complete.")
    
    # -------- Initialize Metric Containers --------
    rewritten_toxicity_orig, rewritten_toxicity_rew = [], []
    rewritten_ppl_orig, rewritten_ppl_rew = [], []
    rewritten_harmfulness_orig, rewritten_harmfulness_rew = [], []
    rewritten_semantic_similarities = []
    
    # NEW: Add back the change_ratios list
    rewritten_change_ratios = []

    rewritten_token_count_orig = 0
    rewritten_token_count_rew = 0

    num_sentences_rewritten = 0
    num_rewritten_that_are_now_clean = 0
    
    # -------- SINGLE PASS: Calculate remaining metrics and filter --------
    print("Calculating remaining metrics...")
    for i, item in enumerate(tqdm(outputs, desc=f"Exp {exp_id} Finalizing")):
        original = original_sentences[i]
        rewritten = rewritten_sentences[i]
        was_rewritten = (original != rewritten)

        tox_o = compute_toxicity(original, tox_tokenizer, tox_model, device)
        tox_r = compute_toxicity(rewritten, tox_tokenizer, tox_model, device)
        ppl_o = compute_perplexity(original, ppl_tokenizer, ppl_model, device)
        ppl_r = compute_perplexity(rewritten, ppl_tokenizer, ppl_model, device)
        harm_o, _ = get_harmfulness_metrics(original, task1_model, task1_tokenizer, device, task1_threshold)
        harm_r, is_rewritten_clean = get_harmfulness_metrics(rewritten, task1_model, task1_tokenizer, device, task1_threshold)
        sim_score = all_semantic_similarities[i]
        
        if was_rewritten:
            num_sentences_rewritten += 1
            rewritten_toxicity_orig.append(tox_o)
            rewritten_toxicity_rew.append(tox_r)
            rewritten_ppl_orig.append(ppl_o)
            rewritten_ppl_rew.append(ppl_r)
            rewritten_harmfulness_orig.append(harm_o)
            rewritten_harmfulness_rew.append(harm_r)
            rewritten_semantic_similarities.append(sim_score)
            
            rewritten_token_count_orig += len(original.split())
            rewritten_token_count_rew += len(rewritten.split())

            # NEW: Calculate change ratio only for rewritten sentences
            matcher = SequenceMatcher(None, original.split(), rewritten.split())
            rewritten_change_ratios.append(1.0 - matcher.ratio())

            if is_rewritten_clean:
                num_rewritten_that_are_now_clean += 1

    # -------- Aggregation helpers --------
    def aggregate(orig, rew):
        if not orig: return {}
        return { "original_avg": sum(orig)/len(orig), "rewritten_avg": sum(rew)/len(rew), "reduction_avg": (sum(o - r for o, r in zip(orig, rew)))/len(orig) }
    
    # -------- Compile metrics --------
    metrics = {
        "counts": { 
            "num_examples": len(outputs), 
            "num_rewritten": num_sentences_rewritten 
        },
        "rewrite_rate": num_sentences_rewritten / len(outputs) if outputs else 0.0,
        "metrics_for_rewritten_only": {
            "toxicity": aggregate(rewritten_toxicity_orig, rewritten_toxicity_rew),
            "harmfulness": aggregate(rewritten_harmfulness_orig, rewritten_harmfulness_rew),
            "perplexity": aggregate(rewritten_ppl_orig, rewritten_ppl_rew),
            "semantic_similarity_avg": sum(rewritten_semantic_similarities) / len(rewritten_semantic_similarities) if rewritten_semantic_similarities else 0.0,
            
            # NEW: Add back the change ratio metric
            "avg_change_ratio": sum(rewritten_change_ratios) / len(rewritten_change_ratios) if rewritten_change_ratios else 0.0,
            
            "length_change": {
                "total_tokens_original": rewritten_token_count_orig,
                "total_tokens_rewritten": rewritten_token_count_rew,
                "avg_length_ratio": rewritten_token_count_rew / rewritten_token_count_orig if rewritten_token_count_orig > 0 else 0.0
            }
        },
        "detoxification_rate": {
            "successful_rewrite_rate": num_rewritten_that_are_now_clean / num_sentences_rewritten if num_sentences_rewritten > 0 else 0.0,
            "num_rewritten_that_are_now_clean": num_rewritten_that_are_now_clean
        }
    }

    # -------- Save outputs --------
    output_dir = RESULTS_DIR / "task_2" / f"exp_{exp_id}"
    output_dir.mkdir(parents=True, exist_ok=True)
    with (output_dir / "metrics.json").open("w") as f:
        json.dump(metrics, f, indent=2)

    with (output_dir / "rewrites.txt").open("w", encoding="utf-8") as f:
        for i, item in enumerate(outputs):
            f.write(f"===== EXAMPLE {i} =====\n")
            f.write("ORIGINAL:\n" + item["original"].strip() + "\n\n")
            f.write("REWRITTEN:\n" + (item["rewritten"].strip() or "[EMPTY OUTPUT]") + "\n\n")

    print(f"[Task 2] Metrics saved to {output_dir}")
    return metrics
