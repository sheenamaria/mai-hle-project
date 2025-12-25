import json
from collections import Counter
from typing import List, Dict, Any

from src.config import RAW_DATA_DIR, RESULTS_DIR


def perform_raw_data_analysis():
    path = RAW_DATA_DIR / "dataset.json"
    with path.open("r", encoding="utf-8") as f:
        raw_data = json.load(f)
        posts = list(raw_data.values())

    total_posts = len(posts)

    # Counters
    hatespeech_count_counter = Counter()
    women_target_count_counter = Counter()
    all_targets = set()
    target_counts = Counter()
    token_lengths = []

    for post in posts:
        annotators = post.get("annotators", [])
        tokens = post.get("post_tokens", [])

        # Token statistics
        token_lengths.append(len(tokens))

        # --- Hatespeech counts ---
        hs_count = sum(1 for a in annotators if a.get("label") == "hatespeech")
        hatespeech_count_counter[hs_count] += 1

        # --- Target analysis ---
        women_count = 0
        for a in annotators:
            targets = a.get("target", [])
            for t in targets:
                if t != "None":
                    all_targets.add(t)
                if t == "Women":
                    women_count += 1  # Count occurrences of each target

        women_target_count_counter[women_count] += 1

    # Token stats
    avg_token_length = sum(token_lengths) / total_posts if total_posts > 0 else 0
    min_token_length = min(token_lengths) if token_lengths else 0
    max_token_length = max(token_lengths) if token_lengths else 0

    # Structured results
    analysis_results = {
        "posts": {
            "total": total_posts,
        },
        "hatespeech_by_annotator_count": {
            "exactly_1": hatespeech_count_counter.get(1, 0),
            "exactly_2": hatespeech_count_counter.get(2, 0),
            "exactly_3": hatespeech_count_counter.get(3, 0),
        },
        "targets": {
            "distinct_count": len(all_targets),
            "distinct_targets": sorted(all_targets),
            "target_counts": dict(target_counts),
        },
        "women_target_by_annotator_count": {
            "exactly_1": women_target_count_counter.get(1, 0),
            "exactly_2": women_target_count_counter.get(2, 0),
            "exactly_3": women_target_count_counter.get(3, 0),
        },
        "token_length": {
            "average": avg_token_length,
            "min": min_token_length,
            "max": max_token_length,
        },
    }

    output_path = RESULTS_DIR / "analysis_results.json"

    with output_path.open("w", encoding="utf-8") as f:
        json.dump(analysis_results, f, indent=2)

    print(f"Analysis saved to {output_path}")


def save_label_statistics(all_posts, train_posts, val_posts, test_posts, ng_keep_prob):
    stats = {
        "overall": compute_label_stats(all_posts),
        "train": compute_label_stats(train_posts),
        "val": compute_label_stats(val_posts),
        "test": compute_label_stats(test_posts),
    }

    output_path = RESULTS_DIR / f"label_statistics_{ng_keep_prob}.json"
    with output_path.open("w", encoding="utf-8") as f:
        json.dump(stats, f, indent=2)


def compute_label_stats(posts):
    # Overall label histogram
    all_label_counts = Counter()

    # Label histogram for posts that contain at least one positive token
    positive_post_label_counts = Counter()

    for post in posts:
        labels = post.get("label", [])
        if not labels:
            continue

        # Count all labels
        for l in labels:
            all_label_counts[l] += 1

        # Check if post has any positive token
        if any(l > 0.0 for l in labels):
            for l in labels:
                positive_post_label_counts[l] += 1

    def format_counts(counter):
        return {
            f"label_{float(k)}": int(v)
            for k, v in sorted(counter.items(), key=lambda x: x[0])
        }

    return {
        "all_posts": {
            "label_counts": format_counts(all_label_counts),
            "total_tokens": sum(all_label_counts.values()),
        },
        "posts_with_label_1": {
            "label_counts": format_counts(positive_post_label_counts),
            "total_tokens": sum(positive_post_label_counts.values()),
        },
    }


def save_annotator_agreement_statistics(filtered_posts):

    stats = {
        "total_number_of_tokens": 0,
        "tokens_exactly_0_annotators": 0,
        "tokens_exactly_1_annotator": 0,
        "tokens_exactly_2_annotators": 0,
        "tokens_exactly_3_annotators": 0,
    }

    for post in filtered_posts:
        num_tokens = len(post.get("post_tokens", []))
        rationales = post.get("rationales", [])
        if not rationales:
            rationales = [[0] * num_tokens for _ in range(3)]
        token_len = len(rationales[0])

        for i in range(token_len):
            votes = sum(r[i] for r in rationales)
            stats["total_number_of_tokens"] += 1

            if votes == 0:
                stats["tokens_exactly_0_annotators"] += 1
            elif votes == 1:
                stats["tokens_exactly_1_annotator"] += 1
            elif votes == 2:
                stats["tokens_exactly_2_annotators"] += 1
            elif votes == 3:
                stats["tokens_exactly_3_annotators"] += 1

    output_path = RESULTS_DIR / "annotator_agreement.json"
    output_path.parent.mkdir(parents=True, exist_ok=True)

    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(stats, f, indent=2)

    print(f"Annotator agreement statistics saved to {output_path}")
