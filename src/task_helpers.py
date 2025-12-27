import torch

from src.config import MODEL_DIR
from src.models.task_1.bert_base_uncased import (
    FrozenBertBaseUncasedTokenClassifier,
)
from src.models.task_1.toxic_bert import FrozenToxicBertTokenClassifier
from src.models.task_1.hate_bert import FrozenHateBertTokenClassifier
from src.models.task_2.mask_rewrite import MaskRewriteGenerator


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

    elif strategy == "":
        raise NotImplementedError("Not implemented yet")

    elif strategy == "":
        raise NotImplementedError("Not implemented yet")

    else:
        raise ValueError(f"Unknown Task 2 strategy: {strategy}")

    return generator


# =====================================================
# Task 2 preprocessing / postprocessing
# =====================================================


def perform_task_2_preprocessing(preprocessing, predictions):
    if preprocessing is None:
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
