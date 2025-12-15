import random
import torch
from transformers import AutoTokenizer
from torch.utils.data import DataLoader


class PostDataset:
    def __init__(self, data):
        self.data = data

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        return self.data[idx]


def create_data_loaders(strategy: str, filtered_posts: list, batch_size=8):

    if strategy != "standard":
        raise ValueError(f"Unknown dataloader strategy: {strategy}")

    examples = []

    for post in filtered_posts:
        tokens = post.get("post_tokens", [])
        rationales = post.get("rationales", [])

        if not tokens or not rationales:
            continue

        label = majority_vote_rationales(rationales)

        if len(tokens) != len(label):
            continue

        examples.append(
            {
                "input": tokens,
                "label": label,
            }
        )

    train_data, val_data, test_data = split_data(examples)

    train_dataset = PostDataset(train_data)
    val_dataset = PostDataset(val_data)
    test_dataset = PostDataset(test_data)

    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        collate_fn=collate_fn,  # ✅ REQUIRED
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        collate_fn=collate_fn,  # ✅ REQUIRED
    )

    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        collate_fn=collate_fn,  # ✅ REQUIRED
    )

    return {
        "train": train_loader,
        "val": val_loader,
        "test": test_loader,
    }


tokenizer = AutoTokenizer.from_pretrained("bert-base-uncased")


def collate_fn(batch):
    """
    batch: List[Dict] with
        - "input": List[str]  (word-level tokens)
        - "label": List[int]  (0/1 per word)
    """

    tokens = [ex["input"] for ex in batch]
    labels = [ex["label"] for ex in batch]

    encoding = tokenizer(
        tokens,
        is_split_into_words=True,
        padding=True,
        truncation=True,
        return_tensors="pt",
        return_offsets_mapping=True,
    )

    batch_size, seq_len = encoding["input_ids"].shape

    aligned_labels = torch.full(
        (batch_size, seq_len),
        fill_value=-100,  # ignored in loss
        dtype=torch.long,
    )

    for i in range(batch_size):
        word_ids = encoding.word_ids(batch_index=i)

        prev_word_id = None
        for j, word_id in enumerate(word_ids):
            if word_id is None:
                continue

            # Assign label only to the FIRST subword
            if word_id != prev_word_id:
                aligned_labels[i, j] = labels[i][word_id]

            prev_word_id = word_id

    return {
        "input_ids": encoding["input_ids"],
        "attention_mask": encoding["attention_mask"],
        "labels": aligned_labels,
    }


# TODO determine if we want this
def majority_vote_rationales(rationales: list[list[int]]) -> list[int]:
    if not rationales:
        return []

    num_annotators = len(rationales)
    token_len = len(rationales[0])

    majority = []
    for i in range(token_len):
        votes = sum(r[i] for r in rationales)
        majority.append(1 if votes >= (num_annotators / 2) else 0)

    return majority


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


tokenizer = AutoTokenizer.from_pretrained("bert-base-uncased")


def collate_fn(batch):
    """
    batch: List[Dict] with
        - "input": List[str]  (word-level tokens)
        - "label": List[int]  (0/1 per word)
    """

    tokens = [ex["input"] for ex in batch]
    labels = [ex["label"] for ex in batch]

    encoding = tokenizer(
        tokens,
        is_split_into_words=True,
        padding=True,
        truncation=True,
        return_tensors="pt",
        return_offsets_mapping=True,
    )

    batch_size, seq_len = encoding["input_ids"].shape

    aligned_labels = torch.full(
        (batch_size, seq_len),
        fill_value=-100,  # ignored in loss
        dtype=torch.long,
    )

    for i in range(batch_size):
        word_ids = encoding.word_ids(batch_index=i)

        prev_word_id = None
        for j, word_id in enumerate(word_ids):
            if word_id is None:
                continue

            # Assign label only to the FIRST subword
            if word_id != prev_word_id:
                aligned_labels[i, j] = labels[i][word_id]

            prev_word_id = word_id

    return {
        "input_ids": encoding["input_ids"],
        "attention_mask": encoding["attention_mask"],
        "labels": aligned_labels,
    }


# TODO determine if we want this
def majority_vote_rationales(rationales: list[list[int]]) -> list[int]:
    if not rationales:
        return []

    num_annotators = len(rationales)
    token_len = len(rationales[0])

    majority = []
    for i in range(token_len):
        votes = sum(r[i] for r in rationales)
        majority.append(1 if votes >= (num_annotators / 2) else 0)

    return majority
