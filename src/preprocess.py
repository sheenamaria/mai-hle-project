from pathlib import Path
import json
from src.config import RAW_DATA_DIR, RESULTS_DIR
from src.dataloader import create_data_loaders
from src.analysis import save_annotator_agreement_statistics


import json


def load_data(strategy, ng_keep_prob) -> None:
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

    for post in all_posts:
        annotators = post.get("annotators", [])
        rationales = post.get("rationales", [])

        if not annotators:
            continue

        targets = [annotator.get("target") for annotator in annotators]

        if all(t == ["Women"] for t in targets):
            if not rationales:
                continue
            else:
                women_only_posts += 1
                filtered_posts.append(post)

        elif any(t == ["Women"] for t in targets) and all(
            t in (["Women"], ["None"]) for t in targets
        ):
            if not rationales:
                continue
            else:
                women_none_mixed_posts += 1
                filtered_posts.append(post)

        elif all(t == ["None"] for t in targets):
            none_only_posts += 1
            filtered_posts.append(post)

    save_annotator_agreement_statistics(filtered_posts)

    # Save statistics
    results = {
        "total_posts": total_posts,
        "all_annotators_target_women": women_only_posts,
        "women_none_mixed_posts": women_none_mixed_posts,
        "all_annotators_target_none": none_only_posts,
        "filtered_posts_total": len(filtered_posts),
    }

    results_path = RESULTS_DIR / "post_filtering.json"
    with results_path.open("w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)

    return create_data_loaders(strategy, filtered_posts, ng_keep_prob)
