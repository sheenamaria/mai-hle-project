import random


class PostDataset:
    def __init__(self, data):
        self.data = data

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        return self.data[idx]


def create_data_loaders(strategy: str, filtered_posts: list):

    if strategy == "standard":
        examples = []

        for post in filtered_posts:
            tokens = post.get("post_tokens", [])
            rationales = post.get("rationales", [])

            # Skip malformed posts
            if not tokens or not rationales:
                continue

            label = majority_vote_rationales(rationales)

            # Ensure alignment
            if len(tokens) != len(label):
                continue

            examples.append(
                {
                    "input": tokens,
                    "label": label,
                }
            )

        # --- split ---
        train_data, val_data, test_data = split_data(examples)

        # --- wrap into datasets ---
        train_loader = PostDataset(train_data)
        val_loader = PostDataset(val_data)
        test_loader = PostDataset(test_data)

        return {
            "train": train_loader,
            "val": val_loader,
            "test": test_loader,
        }

    else:
        raise ValueError(f"Unknown dataloader strategy: {strategy}")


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
