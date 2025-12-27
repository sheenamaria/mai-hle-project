import json
from pathlib import Path

from src.config import RAW_DATA_DIR, RESULTS_DIR
from src.dataloader import create_data_loaders


def load_data(strategy, ng_keep_prob):
    path = RAW_DATA_DIR / "dataset.json"

    with path.open("r", encoding="utf-8") as f:
        raw_data = json.load(f)

    all_posts = list(raw_data.values())

    # Counters
    total_posts = len(all_posts)
    women_only_posts = 0
    women_none_mixed_posts = 0
    none_only_posts = 0
    filtered_posts = []

    # Filter posts
    for post in all_posts:
        annotators = post.get("annotators", [])
        rationales = post.get("rationales", [])

        if not annotators:
            continue

        targets = [annotator.get("target") for annotator in annotators]

        # All annotators target Women
        if all(t == ["Women"] for t in targets):
            if not rationales:
                continue
            women_only_posts += 1
            filtered_posts.append(post)

        # Mixed Women / None targets
        elif any(t == ["Women"] for t in targets) and all(
            t in (["Women"], ["None"]) for t in targets
        ):
            if not rationales:
                continue
            women_none_mixed_posts += 1
            filtered_posts.append(post)

        # All annotators target None
        elif all(t == ["None"] for t in targets):
            none_only_posts += 1
            filtered_posts.append(post)

    # Save statistics
    results = {
        "total_posts": total_posts,
        "all_annotators_target_women": women_only_posts,
        "women_none_mixed_posts": women_none_mixed_posts,
        "all_annotators_target_none": none_only_posts,
        "filtered_posts_total": len(filtered_posts),
    }

    results_path = RESULTS_DIR / "post_filtering_1.json"
    with results_path.open("w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)

    # Create data loaders
    return create_data_loaders(
        strategy=strategy,
        filtered_posts=filtered_posts,
        ng_keep_prob=ng_keep_prob,
    )
