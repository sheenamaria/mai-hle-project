import json
from collections import Counter
from typing import List, Dict, Any

from src.config import RAW_DATA_DIR, RESULTS_DIR

# TODO perform a more in-depth analysis
# TODO create plots on the information acquired


def perform_raw_data_analysis():
    path = RAW_DATA_DIR / "dataset.json"
    with path.open("r", encoding="utf-8") as f:
        raw_data = json.load(f)  # dict with 20148 items
        posts = list(raw_data.values())

    total_posts = len(posts)

    # Counters
    hatespeech_count_counter = Counter()
    women_target_count_counter = Counter()
    all_targets = set()
    target_counts = Counter()  # This will count occurrences of each target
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
                    women_count += 1
                target_counts[t] += 1  # Count occurrences of each target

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
            "target_counts": dict(target_counts),  # Add target counts here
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
