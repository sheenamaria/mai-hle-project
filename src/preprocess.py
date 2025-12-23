from pathlib import Path
import json
from src.config import RAW_DATA_DIR
from src.dataloader import create_data_loaders


def load_data(strategy) -> None:
    path = RAW_DATA_DIR / "dataset.json"
    with path.open("r", encoding="utf-8") as f:
        raw_data = json.load(f)
        all_posts = list(raw_data.values())
        filtered_posts = [post for post in all_posts if filter_posts(post)]

    return create_data_loaders(strategy, filtered_posts)


# Filter such that the post ONLY has the target Women
def filter_posts(post: dict) -> bool:
    women_only_count = 0

    for annotator in post.get("annotators", []):
        targets = annotator.get("target", [])

        # Must be exactly ["Women"]
        if targets == ["Women"]:
            women_only_count += 1

        if women_only_count >= 2:
            return True

    return False


# def filter_posts(post: dict) -> bool:
#     annotators = post.get("annotators", [])
#     if not annotators:
#         return False

#     targets = [annotator.get("target") for annotator in annotators]

#     # Case 1: all annotators say ["Women"]
#     if all(t == ["Women"] for t in targets):
#         return True

#     # Case 2: all annotators say [None]
#     if all(t == [None] for t in targets):
#         return True

#     return False
