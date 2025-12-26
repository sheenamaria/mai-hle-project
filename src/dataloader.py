import random
import json
import torch
from transformers import AutoTokenizer
from torch.utils.data import DataLoader
from collections import Counter
from src.config import RESULTS_DIR


class PostDataset:
    def __init__(self, data):
        self.data = data

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        return self.data[idx]


# Helper: determine target category
def get_target_category(post):
    targets = [tuple(a.get("target")) for a in post.get("annotators", [])]
    unique_targets = set(targets)

    if unique_targets == {("Women",)}:
        return "women_only"
    elif unique_targets == {("None",)}:
        return "none_only"
    elif unique_targets.issubset({("Women",), ("None",)}):
        return "women_none_mixed"
    else:
        return "other"


# Stratified split by target category
def stratified_split_data(data, seed=42):
    random.seed(seed)

    buckets = {
        "women_only": [],
        "none_only": [],
        "women_none_mixed": [],
    }

    for post in data:
        category = get_target_category(post)
        if category in buckets:
            buckets[category].append(post)

    train, val, test = [], [], []

    for posts in buckets.values():
        random.shuffle(posts)
        n = len(posts)

        train_end = int(0.7 * n)
        val_end = int(0.9 * n)

        train.extend(posts[:train_end])
        val.extend(posts[train_end:val_end])
        test.extend(posts[val_end:])

    random.shuffle(train)
    random.shuffle(val)
    random.shuffle(test)

    return train, val, test


# Main data loader creation
def create_data_loaders(
    strategy: str, filtered_posts: list, ng_keep_prob=0.25, batch_size=8
):
    SAMPLING_SEED = 42
    random.seed(SAMPLING_SEED)

    examples = []

    # Counters
    total_posts = len(filtered_posts)
    removed_no_annotators_targets_tokens = 0
    removed_unequal_token_label_len = 0

    all_women = 0
    all_none = 0
    women_none_mixed = 0

    for post in filtered_posts:
        tokens = post.get("post_tokens", [])
        annotators = post.get("annotators", [])
        targets = [annotator.get("target") for annotator in annotators]
        rationales = post.get("rationales", [])

        # Hard filter 1
        if not tokens or not annotators or not targets:
            removed_no_annotators_targets_tokens += 1
            continue

        # Labels
        if not rationales and all(t == ["None"] for t in targets):
            label = [0.0] * len(tokens)
        else:
            label = get_token_labels_soft(annotators, targets, rationales)

        # Hard filter 2
        if len(tokens) != len(label):
            removed_unequal_token_label_len += 1
            continue

        # Target composition stats (after filtering)
        category = get_target_category(post)
        if category == "women_only":
            all_women += 1
        elif category == "none_only":
            all_none += 1
        elif category == "women_none_mixed":
            women_none_mixed += 1

        examples.append(
            {
                "input": tokens,
                "label": label,
                "annotators": annotators,  # needed for stratification
            }
        )

    print(f"Total examples after filtering: {len(examples)} / {total_posts}")

    results = {
        "total_posts": total_posts,
        "removed_no_annotators_targets_tokens": removed_no_annotators_targets_tokens,
        "removed_unequal_token_label_len": removed_unequal_token_label_len,
        "all_annotators_target_women": all_women,
        "women_none_mixed_posts": women_none_mixed,
        "all_annotators_target_none": all_none,
        "filtered_posts_total": len(examples),
    }

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    with open(RESULTS_DIR / "post_filtering_2.json", "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)

    # Stratified split
    train_data, val_data, test_data = stratified_split_data(examples)

    print("Train:", count_categories(train_data))
    print("Val:", count_categories(val_data))
    print("Test:", count_categories(test_data))

    # Training-only negative sampling
    sampled_train_data = []

    for post in train_data:
        labels = post["label"]
        has_positive = any(l > 0.0 for l in labels)

        if has_positive:
            sampled_train_data.append(post)
        else:
            if random.random() <= ng_keep_prob:
                sampled_train_data.append(post)

    print(
        f"Train examples after sampling: "
        f"{len(sampled_train_data)} / {len(train_data)}"
    )

    train_dataset = PostDataset(sampled_train_data)
    val_dataset = PostDataset(val_data)
    test_dataset = PostDataset(test_data)

    collate = make_collate_fn(strategy)

    return {
        "train": DataLoader(
            train_dataset, batch_size=batch_size, shuffle=True, collate_fn=collate
        ),
        "val": DataLoader(
            val_dataset, batch_size=batch_size, shuffle=False, collate_fn=collate
        ),
        "test": DataLoader(
            test_dataset, batch_size=batch_size, shuffle=False, collate_fn=collate
        ),
    }


# Soft token labels
def get_token_labels_soft(
    annotators: list[dict], targets: list[list[str]], rationales: list[list[int]]
) -> list[float]:
    num_annotators = len(annotators)
    token_len = len(rationales[0])

    labels = []
    for i in range(token_len):
        votes = sum(r[i] for r in rationales)
        labels.append(votes / num_annotators)

    return labels


def get_token_labels_soft(
    annotators: list[dict], targets: list[list[str]], rationales: list[list[int]]
) -> list[float]:
    num_annotators = len(annotators)
    token_len = len(rationales[0])

    if (
        any(t == ["Women"] for t in targets)
        and all(t in (["Women"], ["None"]) for t in targets)
        and num_annotators != len(rationales)
    ):
        missing = num_annotators - len(rationales)

        if missing > 0:
            zero_rationale = [0] * token_len
            rationales.extend([zero_rationale] * missing)

    labels = []
    for i in range(token_len):
        votes = sum(r[i] for r in rationales)
        labels.append(votes / num_annotators)

    return labels


# Collate + tokenizer
def make_collate_fn(strategy: str):
    tokenizer = get_tokenizer(strategy)

    def collate_fn(batch):
        tokens = [ex["input"] for ex in batch]
        labels = [ex["label"] for ex in batch]

        encoding = tokenizer(
            tokens,
            is_split_into_words=True,
            padding=True,
            truncation=True,
            return_tensors="pt",
        )

        batch_size, seq_len = encoding["input_ids"].shape

        aligned_labels = torch.full(
            (batch_size, seq_len),
            fill_value=-100.0,
            dtype=torch.float,
        )

        all_word_ids = []

        for i in range(batch_size):
            word_ids = encoding.word_ids(batch_index=i)
            all_word_ids.append(word_ids)

            for j, word_id in enumerate(word_ids):
                if word_id is None:
                    continue

                aligned_labels[i, j] = labels[i][word_id]

        return {
            "input_ids": encoding["input_ids"],
            "attention_mask": encoding["attention_mask"],
            "labels": aligned_labels,
            "tokens": tokens,
            "word_ids": all_word_ids,
        }

    return collate_fn


def get_tokenizer(strategy: str):
    return AutoTokenizer.from_pretrained(strategy)


def count_categories(data):
    return Counter(get_target_category(p) for p in data)
