import json
import nltk
from collections import Counter, defaultdict
from pathlib import Path
from src.config import RAW_DATA_DIR, RESULTS_DIR

nltk.download("averaged_perceptron_tagger_eng")

# Stopwords for vocabulary filtering (not for POS analysis)
STOPWORDS = {
    "a",
    "about",
    "an",
    "are",
    "as",
    "at",
    "be",
    "by",
    "for",
    "from",
    "how",
    "i",
    "in",
    "is",
    "it",
    "of",
    "on",
    "or",
    "that",
    "the",
    "this",
    "to",
    "was",
    "what",
    "when",
    "where",
    "who",
    "will",
    "with",
    "and",
    "but",
    "if",
    "because",
    "until",
    "while",
    "against",
    "between",
    "into",
    "through",
    "during",
    "before",
    "after",
    "above",
    "below",
    "up",
    "down",
    "out",
    "off",
    "over",
    "under",
    "again",
    "further",
    "then",
    "once",
    "here",
    "there",
    "why",
    "all",
    "any",
    "both",
    "each",
    "few",
    "more",
    "most",
    "other",
    "some",
    "such",
    "no",
    "nor",
    "not",
    "only",
    "own",
    "same",
    "so",
    "than",
    "too",
    "very",
    "s",
    "t",
    "can",
    "just",
    "don",
    "should",
    "now",
    "u",
    "user",
    "amp",
    "like",
    "get",
    "he",
    "she",
    "they",
    "we",
    "him",
    "her",
    "them",
    "his",
    "hers",
    "their",
    "ours",
    "mine",
    "my",
    "your",
    "yours",
    "us",
    "me",
    "you",
    "am",
    "been",
    "being",
    "have",
    "has",
    "had",
    "do",
    "does",
    "did",
    "shall",
    "may",
    "might",
    "must",
    "could",
    "would",
    "yet",
    "across",
    "along",
    "among",
    "around",
    "behind",
    "beneath",
    "beside",
    "beyond",
    "despite",
    "except",
    "inside",
    "near",
    "outside",
    "throughout",
    "toward",
    "within",
    "without",
    "these",
    "those",
    "every",
    "etc",
    "oh",
    "ah",
    "wow",
    "ugh",
    "hey",
    "hmm",
    "rt",
    "via",
    "lol",
    "omg",
    "<number>",
}


def extract_spans_and_tokens(rationale_mask, tokens):
    """Extract continuous spans and collect marked tokens."""
    spans = []
    marked_tokens = []
    current_span = 0

    for idx, is_marked in enumerate(rationale_mask):
        if is_marked == 1 and idx < len(tokens):
            current_span += 1
            marked_tokens.append(tokens[idx])
        else:
            if current_span > 0:
                spans.append(current_span)
            current_span = 0

    if current_span > 0:
        spans.append(current_span)

    return spans, marked_tokens


def perform_raw_data_analysis():
    """
    Analyze HateXplain dataset for women-targeted harmful content.

    Outputs:
    - Dataset quality metrics (annotator agreement)
    - Sexism detection subset characteristics
    - Linguistic patterns of harmful language
    """

    # Load data
    with (RAW_DATA_DIR / "dataset.json").open("r", encoding="utf-8") as f:
        posts = list(json.load(f).values())

    total_posts = len(posts)
    print(f"Analyzing {total_posts} posts...\n")

    # Global metrics
    all_targets = set()
    target_counts = Counter()
    label_agreement_dist = defaultdict(int)

    # Women-specific metrics
    women_posts = {
        "total": 0,
        "intersectional": 0,
        "hatespeech_counts": defaultdict(int),
        "offensive_counts": defaultdict(int),
        "women_target_counts": defaultdict(int),
        "high_agreement": 0,  # All annotators agree
        "moderate_agreement": 0,  # Majority agrees
        "low_agreement": 0,  # Single annotator
    }

    # Span analysis (women-only targets)
    span_data = {
        "lengths": [],
        "harmful_tokens_all": [],  # For POS analysis (includes stopwords)
        "post_vocab_sets": [],  # For document frequency
        "vocab_counter": Counter(),  # For total occurrences
        "posts_analyzed": 0,
        "posts_empty_rationales": 0,
        "total_tokens": 0,
    }

    # Process posts
    for idx, post in enumerate(posts):
        if idx % 1000 == 0 and idx > 0:
            print(f"  Progress: {idx}/{total_posts}")

        annotators = post.get("annotators", [])
        tokens = post.get("post_tokens", [])
        rationales = post.get("rationales", [])

        if not annotators:
            continue

        # Analyze annotations
        labels = []
        harmful_targets = set()
        hs_count = off_count = women_count = 0

        for ann in annotators:
            label = ann.get("label")
            labels.append(label)
            targets = [t for t in ann.get("target", []) if t != "None"]

            all_targets.update(targets)
            target_counts.update(targets)

            if label in ("hatespeech", "offensive"):
                harmful_targets.update(targets)
                if label == "hatespeech":
                    hs_count += 1
                else:
                    off_count += 1

                if "Women" in targets:
                    women_count += 1

        # Track label agreement
        label_counts = Counter(labels)
        max_agreement = max(label_counts.values())
        label_agreement_dist[max_agreement] += 1

        # Skip if no women targeting
        if women_count == 0:
            continue

        # Women-targeted harmful post found
        women_posts["total"] += 1
        women_posts["hatespeech_counts"][hs_count] += 1
        women_posts["offensive_counts"][off_count] += 1
        women_posts["women_target_counts"][women_count] += 1

        if len(harmful_targets) > 1 and "Women" in harmful_targets:
            women_posts["intersectional"] += 1

        # Determine agreement level
        num_ann = len(annotators)
        if max_agreement == num_ann and women_count == num_ann:
            women_posts["high_agreement"] += 1
        elif max_agreement >= (num_ann + 1) // 2 and women_count >= (num_ann + 1) // 2:
            women_posts["moderate_agreement"] += 1
        else:
            women_posts["low_agreement"] += 1

        # Extract spans (only for women-exclusive targets)
        if harmful_targets == {"Women"} and rationales:
            span_data["total_tokens"] += len(tokens)
            post_vocab = set()
            span_extracted = False

            for ann_idx, ann in enumerate(annotators):
                if (
                    ann.get("label") in ("hatespeech", "offensive")
                    and "Women" in ann.get("target", [])
                    and ann_idx < len(rationales)
                ):

                    rationale = rationales[ann_idx]
                    if len(rationale) != len(tokens):
                        continue

                    span_extracted = True
                    spans, marked_tokens = extract_spans_and_tokens(rationale, tokens)
                    span_data["lengths"].extend(spans)
                    span_data["harmful_tokens_all"].extend(marked_tokens)

                    # Collect unique words for this post (stopword-filtered)
                    for token in marked_tokens:
                        token_lower = token.lower()
                        if (
                            token_lower not in STOPWORDS
                            and len(token_lower) > 1
                            and token_lower.isalpha()
                        ):
                            post_vocab.add(token_lower)
                            span_data["vocab_counter"][token_lower] += 1

            if post_vocab:
                span_data["post_vocab_sets"].append(post_vocab)
                span_data["posts_analyzed"] += 1
            elif span_extracted:
                span_data["posts_empty_rationales"] += 1

    print(f"✓ Analysis complete\n")

    # POS tagging (batch process all harmful tokens)
    pos_counts = Counter()
    if span_data["harmful_tokens_all"]:
        print("  Running POS tagging...")
        tagged = nltk.pos_tag(span_data["harmful_tokens_all"])
        for _, tag in tagged:
            if tag.startswith("NN"):
                pos_counts["noun"] += 1
            elif tag.startswith("JJ"):
                pos_counts["adjective"] += 1
            elif tag.startswith("VB"):
                pos_counts["verb"] += 1
            else:
                pos_counts["other"] += 1

    total_pos = sum(pos_counts.values())

    # Calculate document frequency
    doc_freq = Counter()
    for vocab_set in span_data["post_vocab_sets"]:
        doc_freq.update(vocab_set)

    # Build results
    results = {
        "dataset_overview": {
            "total_posts": total_posts,
            "annotators_per_post": 3,
            "labels": ["normal", "offensive", "hatespeech"],
            "target_groups": sorted(all_targets),
            "target_counts": target_counts,
            "women_annotations": {
                "count": target_counts.get("Women", 0),
                "percentage_of_all_targets": (
                    round(
                        100
                        * target_counts.get("Women", 0)
                        / sum(target_counts.values()),
                        1,
                    )
                    if target_counts
                    else 0
                ),
            },
            "label_distribution": {
                "normal": (
                    sum(label_counts[label] for label in ["normal"])
                    if "label_counts" in locals()
                    else 0
                ),
                "offensive": (
                    sum(label_counts[label] for label in ["offensive"])
                    if "label_counts" in locals()
                    else 0
                ),
                "hatespeech": (
                    sum(label_counts[label] for label in ["hatespeech"])
                    if "label_counts" in locals()
                    else 0
                ),
            },
        },
        "annotation_quality": {
            "description": "Inter-annotator agreement on labels across all posts",
            "perfect_agreement": {
                "posts": label_agreement_dist[3],
                "percentage": round(100 * label_agreement_dist[3] / total_posts, 1),
            },
            "majority_agreement": {
                "posts": label_agreement_dist[2],
                "percentage": round(100 * label_agreement_dist[2] / total_posts, 1),
            },
            "no_agreement": {
                "posts": label_agreement_dist[1],
                "percentage": round(100 * label_agreement_dist[1] / total_posts, 1),
            },
        },
        "women_targeted_subset": {
            "description": "Posts with at least one harmful label (hatespeech/offensive) targeting women",
            "total_posts": women_posts["total"],
            "percentage_of_dataset": round(100 * women_posts["total"] / total_posts, 1),
            "intersectionality": {
                "posts_targeting_multiple_groups": women_posts["intersectional"],
                "percentage": (
                    round(100 * women_posts["intersectional"] / women_posts["total"], 1)
                    if women_posts["total"]
                    else 0
                ),
            },
            "severity_distribution": {
                "description": "Number of annotators marking as hatespeech or offensive",
                "predominantly_hatespeech": {
                    "posts": women_posts["hatespeech_counts"][2]
                    + women_posts["hatespeech_counts"][3],
                    "percentage": (
                        round(
                            100
                            * (
                                women_posts["hatespeech_counts"][2]
                                + women_posts["hatespeech_counts"][3]
                            )
                            / women_posts["total"],
                            1,
                        )
                        if women_posts["total"]
                        else 0
                    ),
                },
                "predominantly_offensive": {
                    "posts": women_posts["offensive_counts"][2]
                    + women_posts["offensive_counts"][3],
                    "percentage": (
                        round(
                            100
                            * (
                                women_posts["offensive_counts"][2]
                                + women_posts["offensive_counts"][3]
                            )
                            / women_posts["total"],
                            1,
                        )
                        if women_posts["total"]
                        else 0
                    ),
                },
                "mixed_or_borderline": {
                    "posts": women_posts["low_agreement"],
                    "percentage": (
                        round(
                            100 * women_posts["low_agreement"] / women_posts["total"], 1
                        )
                        if women_posts["total"]
                        else 0
                    ),
                },
            },
            "confidence_levels": {
                "description": "Agreement on harmful label AND women target",
                "high": {
                    "posts": women_posts["high_agreement"],
                    "percentage": (
                        round(
                            100 * women_posts["high_agreement"] / women_posts["total"],
                            1,
                        )
                        if women_posts["total"]
                        else 0
                    ),
                },
                "moderate": {
                    "posts": women_posts["moderate_agreement"],
                    "percentage": (
                        round(
                            100
                            * women_posts["moderate_agreement"]
                            / women_posts["total"],
                            1,
                        )
                        if women_posts["total"]
                        else 0
                    ),
                },
                "low": {
                    "posts": women_posts["low_agreement"],
                    "percentage": (
                        round(
                            100 * women_posts["low_agreement"] / women_posts["total"], 1
                        )
                        if women_posts["total"]
                        else 0
                    ),
                },
            },
            "span_annotations": {
                "posts_with_usable_spans": span_data["posts_analyzed"],
                "posts_with_empty_spans": span_data["posts_empty_rationales"],
                "coverage": (
                    round(100 * span_data["posts_analyzed"] / women_posts["total"], 1)
                    if women_posts["total"]
                    else 0
                ),
            },
        },
        "harmful_language_patterns": {
            "description": "Analysis of women-exclusive harmful spans (hatespeech/offensive)",
            "note": f"Based on {span_data['posts_analyzed']} posts where women was the only harmful target",
            "span_characteristics": {
                "total_spans": len(span_data["lengths"]),
                "avg_span_length": (
                    round(sum(span_data["lengths"]) / len(span_data["lengths"]), 2)
                    if span_data["lengths"]
                    else 0
                ),
                "max_span_length": (
                    max(span_data["lengths"]) if span_data["lengths"] else 0
                ),
                "multi_word_span_ratio": (
                    round(
                        len([s for s in span_data["lengths"] if s > 1])
                        / len(span_data["lengths"]),
                        2,
                    )
                    if span_data["lengths"]
                    else 0
                ),
                "avg_harmful_tokens_per_post": (
                    round(sum(span_data["lengths"]) / span_data["posts_analyzed"], 1)
                    if span_data["posts_analyzed"]
                    else 0
                ),
                "harmful_density_percentage": (
                    round(
                        sum(span_data["lengths"]) / span_data["total_tokens"] * 100, 1
                    )
                    if span_data["total_tokens"]
                    else 0
                ),
            },
            "vocabulary": {
                "unique_keywords": len(span_data["vocab_counter"]),
                "total_occurrences": sum(span_data["vocab_counter"].values()),
                "lexical_diversity": (
                    round(
                        len(span_data["vocab_counter"])
                        / sum(span_data["vocab_counter"].values()),
                        3,
                    )
                    if span_data["vocab_counter"]
                    else 0
                ),
            },
            "pos_distribution": {
                "description": "Part-of-speech analysis of ALL harmful tokens (including stopwords)",
                "noun_pct": (
                    round(100 * pos_counts["noun"] / total_pos, 1) if total_pos else 0
                ),
                "adjective_pct": (
                    round(100 * pos_counts["adjective"] / total_pos, 1)
                    if total_pos
                    else 0
                ),
                "verb_pct": (
                    round(100 * pos_counts["verb"] / total_pos, 1) if total_pos else 0
                ),
                "other_pct": (
                    round(100 * pos_counts["other"] / total_pos, 1) if total_pos else 0
                ),
            },
            "top_harmful_words": {
                word: {
                    "doc_frequency": count,
                    "doc_percentage": (
                        round(100 * count / span_data["posts_analyzed"], 1)
                        if span_data["posts_analyzed"]
                        else 0
                    ),
                    "total_occurrences": span_data["vocab_counter"][word],
                    "avg_per_post": (
                        round(span_data["vocab_counter"][word] / count, 1)
                        if count
                        else 0
                    ),
                }
                for word, count in doc_freq.most_common(50)
            },
        },
    }

    # Save
    output_path = RESULTS_DIR / "analysis_results.json"
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)

    print(f"✓ Results saved to {output_path}")
    print(f"✓ Women-targeted harmful posts: {women_posts['total']}")
    print(f"✓ Posts with span annotations: {span_data['posts_analyzed']}")
    print(f"✓ Unique harmful keywords: {len(span_data['vocab_counter'])}\n")

    return results


if __name__ == "__main__":
    perform_raw_data_analysis()
