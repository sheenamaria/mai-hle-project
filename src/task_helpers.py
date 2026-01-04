import torch

from src.config import MODEL_DIR
from src.models.task_1.bert_base_uncased import (
    FrozenBertBaseUncasedTokenClassifier,
)
from src.models.task_1.toxic_bert import FrozenToxicBertTokenClassifier
from src.models.task_1.hate_bert import FrozenHateBertTokenClassifier
from src.models.task_2.mask_rewrite import MaskRewriteGenerator
from src.models.task_2.bert_mlm_rewrite import BertMLMRewriteGenerator
from src.models.task_2.bert_mlm_rewrite2 import BertMLMRewriteGenerator2
from src.models.task_2.hate_bert_mlm_rewrite import HateBertMLMRewriteGenerator
 
# =====================================================
# Task 1 models
# =====================================================


def get_task_1_model(strategy, **model_kwargs):
    if strategy == "bert-base-uncased":
        model = FrozenBertBaseUncasedTokenClassifier(**model_kwargs)

    elif strategy == "unitary/toxic-bert":
        model = FrozenToxicBertTokenClassifier(**model_kwargs)

    elif strategy == "GroNLP/hatebert":
        model = FrozenHateBertTokenClassifier(**model_kwargs)

    else:
        raise ValueError(f"Unknown Task 1 strategy: {strategy}")

    return model


def get_trained_task_1_model(best_exp_config):
    model = get_task_1_model(best_exp_config["strategy"])

    path = MODEL_DIR / f"exp_{best_exp_config['id']}" / "model.pt"
    model.load_state_dict(torch.load(path, map_location="cpu"))

    model.eval()
    return model


# =====================================================
# Task 2 models
# =====================================================


def get_task_2_model(strategy):
    if strategy == "mask_rewrite":
        generator = MaskRewriteGenerator()

    elif strategy == "bert_mlm_rewrite":
        generator = BertMLMRewriteGenerator()

    elif strategy == "bert_mlm_rewrite2":
        generator = BertMLMRewriteGenerator2()
    
    elif strategy == "hate_bert_mlm_rewrite":
        generator = HateBertMLMRewriteGenerator()

    else:
        raise ValueError(f"Unknown Task 2 strategy: {strategy}")

    return generator


# =====================================================
# Task 2 preprocessing / postprocessing
# =====================================================


def merge_spans(tokens, labels):
    """
    Merge consecutive harmful tokens (label == 1) into spans.

    Returns:
        merged_tokens: list[str]
        merged_labels: list[int]
    """
    merged_tokens = []
    merged_labels = []

    i = 0
    while i < len(tokens):
        if labels[i] == 1:
            # start of a harmful span
            span_tokens = [tokens[i]]
            i += 1
            while i < len(tokens) and labels[i] == 1:
                span_tokens.append(tokens[i])
                i += 1

            merged_tokens.append(" ".join(span_tokens))
            merged_labels.append(1)
        else:
            merged_tokens.append(tokens[i])
            merged_labels.append(0)
            i += 1

    return merged_tokens, merged_labels

def perform_task_2_preprocessing(preprocessing, predictions):
    if preprocessing is None:
        return predictions
    if preprocessing == "merge_spans":
        for item in predictions:
            tokens = item.get("tokens")
            labels = item.get("labels")

            if tokens is None or labels is None:
                continue

            merged_tokens, merged_labels = merge_spans(tokens, labels)

            item["tokens"] = merged_tokens
            item["labels"] = merged_labels

        return predictions

    raise ValueError(f"Unknown task 2 preprocessing: {preprocessing}")

def perform_task_2_postprocessing(postprocessing, outputs):
    if postprocessing is None:
        return outputs

    if postprocessing == "strip</s>":
        for item in outputs:
            if "rewritten" in item and item["rewritten"]:
                item["rewritten"] = item["rewritten"].replace("</s>", "").strip()
        return outputs

    raise ValueError(f"Unknown task 2 postprocessing: {postprocessing}")


# =====================================================
# Prediction utilities
# =====================================================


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
