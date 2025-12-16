from pathlib import Path
import json
from src.config import RAW_DATA_DIR
from src.dataloader import create_data_loaders


def preprocess(strategy: str) -> None:
    if strategy is None:
        print("Default preprocessing for task 1...")
        path = RAW_DATA_DIR / "dataset.json"
        with path.open("r", encoding="utf-8") as f:
            raw_data = json.load(f)
            all_posts = list(raw_data.values())
            filtered_posts = [post for post in all_posts if filter_posts(post)]
    else:
        raise ValueError(f"Unknown preprocessing strategy: {strategy}")

    return create_data_loaders("standard", filtered_posts)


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
