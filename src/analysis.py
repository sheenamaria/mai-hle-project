import json
from collections import Counter
from pathlib import Path
from src.config import RAW_DATA_DIR, RESULTS_DIR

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
    "women",
    "<number>",
}

# -----------------------------
# Helper functions
# -----------------------------

def valid_annotators(annotators):
    """Returns a list of annotators that have at least a target."""
    return [ann for ann in annotators 
            #if len(ann.get("target", [])) > 0
            ]

def compute_annotator_counts(posts): 
    """Counts the number of valid annotators per post."""
    annotator_counts = Counter(len(valid_annotators(post.get("annotators", []))) for post in posts)
    return dict(annotator_counts)

def annotator_requires_rationale(ann):
    return (
        #ann.get("label") in {"offensive", "hatespeech"} and
        "Women" in ann.get("target", [])
    )

def has_complete_rationales(post):
    
    """ Return True if all annotators with 'Women' target have a rationale that is not None.
    Ignore rationales for 'None' targets.  """
    
    annotators = post.get("annotators", [])
    rationales = post.get("rationales", [])

    # rationale index
    rationale_idx = 0
    for ann in annotators:
        if "Women" in ann.get("target", []):
            # Check that a corresponding rationale exists
            if rationale_idx >= len(rationales) or rationales[rationale_idx] is None:
                return False
            rationale_idx += 1  # advance only for "Women" targets
        else:
            # skip rationales for "None" targets
            continue

    return True

""" def has_complete_rationales(post):
    
    Return True if all annotators with 'Women' in target have a rationale that is not None.
    Ignore rationales for other targets.
    
    annotators = post.get("annotators", [])
    rationales = post.get("rationales", [])

    # Extract rationales only for "Women" targets
    women_rationales = [
        r for ann, r in zip(annotators, rationales)
        if "Women" in ann.get("target", [])
    ]

    # Check that all these rationales exist and are not None
    return all(r is not None for r in women_rationales) """



def count_posts_missing_rationales(posts):
    return sum(
        not has_complete_rationales(post)
        for post in posts
    )


def compute_rationale_word_agreement(posts):
    agreement = Counter({
        "all_zero": 0,
        "two_zero_one": 0,
        "one_zero_two": 0,
        "all_one": 0
    })

    for post in posts:
        tokens = post["post_tokens"]
        num_tokens = len(tokens)
        annotators = valid_annotators(post.get("annotators", []))
        raw_rationales = post.get("rationales", [])

        # Build rationale vectors aligned to annotators
        rationales = []
        rationale_idx = 0

        for ann in annotators:
            if annotator_requires_rationale(ann):
                rationales.append(raw_rationales[rationale_idx])
                rationale_idx += 1
            else:
                rationales.append([0] * num_tokens)

        # Safety check (optional but recommended)
        assert len(rationales) == 3

        for t in range(num_tokens):
            ones = sum(r[t] for r in rationales)

            if ones == 0:
                agreement["all_zero"] += 1
            elif ones == 1:
                agreement["two_zero_one"] += 1
            elif ones == 2:
                agreement["one_zero_two"] += 1
            else:
                agreement["all_one"] += 1

    return dict(agreement)


def targets_women_or_none_only(annotators):
    """
    Returns True iff:
    - every annotator has a non-empty target list
    - all targets are restricted to {"Women", "None"}
    """
    allowed = {"Women", "None"}
    for ann in annotators:
        targets = ann.get("target", [])
        if not targets:  # exclude empty target annotations
            return False
        if not set(targets).issubset(allowed):
            return False
    return True

def has_women_target(annotators):
    """Returns True if at least one annotator includes 'Women' as a target."""
    return any("Women" in ann.get("target", []) for ann in annotators)

def all_none_target(annotators):
    """Returns True if all annotators labeled the target as exactly ['None'].""" 
    return all(ann.get("target") == ["None"] for ann in annotators)

def is_harmful_post(annotators):
    """Returns True if at least one annotator labeled the post as offensive or hatespeech."""
    return any(ann.get("label") in {"offensive", "hatespeech"} for ann in annotators)

def classify_severity(annotators):
    """
    Classifies a post based on majority harmful label:
    - predominantly_hatespeech: ≥2 hatespeech labels
    - predominantly_offensive: ≥2 offensive labels
    - normal: all normal
    - mixed: anything else
    """
    labels = [ann.get("label") for ann in annotators]
    if all(label == "normal" for label in labels):
        return "normal"
    if labels.count("hatespeech") >= 2:
        return "predominantly_hatespeech"
    if labels.count("offensive") >= 2:
        return "predominantly_offensive"
    return "mixed"


# -----------------------------
# Main analysis
# -----------------------------

def perform_raw_data_analysis():
    """Analyzes HateXplain dataset and outputs structured statistics."""
    
    # Load dataset
    with (RAW_DATA_DIR / "dataset.json").open("r", encoding="utf-8") as f:
        posts = list(json.load(f).values())

    total_posts = len(posts)
    print(f"Analyzing {total_posts} posts...\n")

    # Dataset-wide counters
    dataset_target_counts = Counter()
    dataset_severity_counts = Counter({
        "normal": 0,
        "predominantly_offensive": 0,
        "predominantly_hatespeech": 0,
        "mixed": 0
    })

    # Filtered subset (Women/None)
    posts_with_women_target = []
    posts_with_all_none_target = []
    harmful_posts = []
    non_harmful_posts = []

    # Women-targeted & harmful
    women_harmful_count = 0

    # Vocab counter
    women_harmful_vocab_occurrences = Counter()
    women_harmful_vocab_docfrequency = Counter()

    # -----------------------------
    # Single pass over posts
    # -----------------------------
    for post in posts:
        annotators = post.get("annotators", [])
        if not annotators:
            continue

        # Annotation-level target counts
        for ann in annotators:
            targets = [t for t in ann.get("target", []) if t != "None"]
            dataset_target_counts.update(targets)

        # Compute dataset-wide severity
        severity = classify_severity(annotators)
        dataset_severity_counts[severity] += 1

    # -----------------------------
    # Filter Women/None-only posts
    # -----------------------------    
    
    women_none_posts = [
        post for post in posts
        if targets_women_or_none_only(valid_annotators(post.get("annotators", [])))
    ]

    # -----------------------------
    # Data Quality Filtering
    # -----------------------------  

    # Missing rationale counts
    missing_rationales_posts = count_posts_missing_rationales(women_none_posts)
    
    # Annotator counts
    annotator_count_stats = compute_annotator_counts(women_none_posts)

    # Replace your cleaned_posts definition with this:

    cleaned_posts = [
    post for post in women_none_posts
    if len(post.get("annotators", [])) == 3
    and has_complete_rationales(post)
]
    """cleaned_posts = []
      for post in women_none_posts:
        annotators = post.get("annotators", [])
        if len(annotators) != 3:
            continue

        rationales = post.get("rationales", [])
        rationale_idx = 0
        valid = True

        for ann in annotators:
            if "Women" in ann.get("target", []):
                # **Discard if missing rationale**
                if rationale_idx >= len(rationales) or rationales[rationale_idx] is None:
                    valid = False
                    break
                rationale_idx += 1

        if valid:
            cleaned_posts.append(post) """



    """ cleaned_posts = [
    post for post in women_none_posts
    if len(valid_annotators(post.get("annotators", []))) == 3
    and has_complete_rationales(post)
] """

    print(f"Filtered to {len(cleaned_posts)} posts with exactly 3 annotators and complete rationales")
    total_posts_with_3_annotators_and_complete_rationales = len(cleaned_posts)

    all_women = 0
    two_women = 0
    one_women = 0
    all_none = 0
   

    for post in cleaned_posts:
        annotators = valid_annotators(post.get("annotators", []))

        has_women = has_women_target(annotators)
        is_none_only = all_none_target(annotators)
        harmful = is_harmful_post(annotators)

        num_women = sum("Women" in ann.get("target", []) for ann in annotators)
        if num_women == 3:
            all_women +=1
        elif num_women ==2:
            two_women +=1
        elif num_women ==1:
            one_women +=1
        elif num_women == 0:
            all_none +=1


        if has_women:
            posts_with_women_target.append(post)
        if is_none_only:
            posts_with_all_none_target.append(post)
        if harmful:
            harmful_posts.append(post)
        else:
            non_harmful_posts.append(post)

        # Women-targeted & harmful severity counts
        if has_women and harmful:
            seen_tokens = set()
            women_harmful_count += 1

            rationales = post.get("rationales", [])
            rationale_idx = 0

            for ann in annotators:
                targets = [t for t in ann.get("target", []) if t != "None"]
                if targets:
                    if ann.get("label") in {"offensive", "hatespeech"}:
                        if "Women" in ann.get("target", []):
                            if rationale_idx < len(rationales) and rationales[rationale_idx]:
                                rationale = rationales[rationale_idx]
                                tokens = post["post_tokens"]
                                for token, flag in zip(tokens, rationale):
                                    token_lower = token.lower()
                                    if flag and token_lower not in STOPWORDS:                  
                                        women_harmful_vocab_occurrences[token_lower] += 1
                                        if token_lower not in seen_tokens:
                                            women_harmful_vocab_docfrequency[token_lower] += 1
                                            seen_tokens.add(token_lower)
                    rationale_idx += 1
        

    
    """ all_women = sum(count for pattern, count in agreement_counter.items() if set(pattern) == {"Women"})
    one_women = sum(count for pattern, count in agreement_counter.items() if pattern.count("Women") == 1 and pattern.count("None") == 2)
    two_women = sum(count for pattern, count in agreement_counter.items() if pattern.count("Women") == 2 and pattern.count("None") == 1)
    all_none = sum(count for pattern, count in agreement_counter.items() if set(pattern) == {"None"}) """
    rationale_word_agreement = compute_rationale_word_agreement(cleaned_posts)

    # Vocab statistics
    total_occurrences = sum(women_harmful_vocab_occurrences.values())
    unique_keywords = len(women_harmful_vocab_occurrences)
    lexical_diversity = round(unique_keywords / total_occurrences, 3) if total_occurrences else 0

    top_20_by_occurrence = women_harmful_vocab_occurrences.most_common(20)
    top_20_by_doc_freq = women_harmful_vocab_docfrequency.most_common(20)


    # -----------------------------
    # Build results JSON
    # -----------------------------
    results = {
        "dataset_overview": {
            "description": "Full dataset statistics, including post-level severity and target counts.",
            "total_posts": total_posts,
            "annotation_level_target_counts": dict(dataset_target_counts),
            "post_severity_distribution": dict(dataset_severity_counts),
        },
        
       "filtered_subset": {
            "description": (
                "Posts where all annotator targets are restricted to 'Women' or 'None' "
                "(no empty targets)."
            ),
            "subset_size": len(women_none_posts),
            "percentage_of_dataset": round(100 * len(women_none_posts) / total_posts, 2),
            "data_quality_and_cleaning": {
                "description": "From the Women/None-only subset, we filter posts to ensure data quality: "
                "exactly 3 annotators and complete rationales where expected, i.e. for annotators with non-none targets.",
                "annotator_count_distribution": annotator_count_stats,
                "posts_missing_rationales": missing_rationales_posts,
                "cleaned_dataset_size": total_posts_with_3_annotators_and_complete_rationales,
                
            },
            "harmfulness_breakdown": {
                "harmful_posts": len(harmful_posts),
                "non_harmful_posts": len(non_harmful_posts),
            },
            "target_breakdown": {
                "posts_with_women_target": len(posts_with_women_target),
                "posts_with_none_target": len(posts_with_all_none_target),
            },
            "annotator_agreement": {
                "target_agreement": {
                    "all_women": all_women,
                    "two_women": two_women,
                    "one_women": one_women,
                    "all_none": all_none,
                },
                "rationale_word_agreement": {
                    "description": (
                        "Word-level agreement on rationale annotations for the Women/None-only subset. "
                        "Posts include exactly three annotators. Annotators with non-harmful labels "
                        "are treated as providing all-zero rationales."
                    ),
                    "counts": rationale_word_agreement
                }
       },
        },
        "women_targeted_harmful_posts": {
            "description": (
                "Posts in the filtered subset that target Women and are harmful "
                "(at least one annotator)."
            ),
            "total_posts": women_harmful_count,
            "vocabulary_statistics": {
                "total_keyword_occurrences": total_occurrences,
                "unique_keywords": unique_keywords,
                "lexical_diversity": lexical_diversity,
                "top_20_keywords_by_occurrence": top_20_by_occurrence,
                "top_20_keywords_by_document_frequency": top_20_by_doc_freq
            }
        }
    }

    # -----------------------------
    # Save results
    # -----------------------------
    output_path = RESULTS_DIR / "analysis_results.json"
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)

    print(f"✓ Results saved to {output_path}")
    return results
