import random
import torch
from transformers import AutoTokenizer
from torch.utils.data import DataLoader
import json
from src.config import RESULTS_DIR
from src.analysis import save_label_statistics


class PostDataset:
    def __init__(self, data):
        self.data = data

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        return self.data[idx]


def create_data_loaders(
    strategy: str, filtered_posts: list, ng_keep_prob=0.25, batch_size=8
):

    SAMPLING_SEED = 42
    random.seed(SAMPLING_SEED)

    examples = []

    for post in filtered_posts:
        tokens = post.get("post_tokens", [])
        annotators = post.get("annotators", [])
        targets = [annotator.get("target") for annotator in annotators]
        rationales = post.get("rationales", [])

        if not tokens or not annotators or not targets:
            continue

        if not rationales and all(t == ["None"] for t in targets):
            label = [0.0] * len(tokens)
        else:
            label = get_token_labels_soft(annotators, targets, rationales)

        if len(tokens) != len(label):
            continue

        examples.append(
            {
                "input": tokens,
                "label": label,
            }
        )

    print(f"Total examples after sampling: {len(examples)} / {len(filtered_posts)}")

    train_data, val_data, test_data = split_data(examples)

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

    save_label_statistics(
        all_posts=examples,
        train_posts=sampled_train_data,
        val_posts=val_data,
        test_posts=test_data,
        ng_keep_prob=ng_keep_prob,
    )

    train_dataset = PostDataset(sampled_train_data)
    val_dataset = PostDataset(val_data)
    test_dataset = PostDataset(test_data)

    collate = make_collate_fn(strategy)

    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        collate_fn=collate,
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        collate_fn=collate,
    )

    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        collate_fn=collate,
    )

    return {
        "train": train_loader,
        "val": val_loader,
        "test": test_loader,
    }


def get_token_labels_soft(
    annotators: list[dict], targets: list[list[str]], rationales: list[list[int]]
) -> list[float]:
    num_annotators = len(annotators)
    token_len = len(rationales[0])

    # if (
    #     any(t == ["Women"] for t in targets)
    #     and all(t in (["Women"], ["None"]) for t in targets)
    #     and num_annotators != len(rationales)
    # ):
    #     missing = num_annotators - len(rationales)

    #     if missing > 0:
    #         zero_rationale = [0] * token_len
    #         rationales.extend([zero_rationale] * missing)

    labels = []
    for i in range(token_len):
        votes = sum(r[i] for r in rationales)
        labels.append(votes / num_annotators)

    return labels


def split_data(data, seed=42):
    random.seed(seed)
    random.shuffle(data)

    n = len(data)
    train_end = int(0.7 * n)
    val_end = int(0.9 * n)

    train = data[:train_end]
    val = data[train_end:val_end]
    test = data[val_end:]

    return train, val, test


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
