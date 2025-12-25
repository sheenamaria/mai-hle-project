import json
import matplotlib.pyplot as plt
from src.config import RESULTS_DIR, PLOTS_DIR
from pypalettes import load_cmap
import numpy as np


cmap = load_cmap("PurplePinks")


def visualize():
    visualize_target_counts()
    plot_label_statistics()


def visualize_target_counts():
    analysis_file = RESULTS_DIR / "analysis_results.json"

    with analysis_file.open("r", encoding="utf-8") as f:
        analysis = json.load(f)

    target_counts = analysis["targets"]["target_counts"]

    # Sort targets by count (descending)
    targets = list(target_counts.keys())
    counts = list(target_counts.values())

    # Colors from palette
    colors = cmap.colors[: len(targets)]

    # Create plot
    plt.figure(figsize=(10, 6))
    plt.bar(targets, counts, color=colors)

    plt.title("Target Frequency Across Annotators")
    plt.xlabel("Target Group")
    plt.ylabel("Count")

    plt.xticks(rotation=45, ha="right")
    plt.tight_layout()

    # Ensure plots directory exists
    PLOTS_DIR.mkdir(parents=True, exist_ok=True)

    output_path = PLOTS_DIR / "target_counts_barplot.png"
    plt.savefig(output_path, dpi=300)
    plt.close()

    print(f"Target count plot saved to {output_path}")


def plot_label_statistics():
    stats_path = RESULTS_DIR / "label_statistics.json"

    with open(stats_path, "r", encoding="utf-8") as f:
        stats = json.load(f)

    overall = stats["overall"]

    all_posts = overall["all_posts"]
    harmful_posts = overall["posts_with_label_1"]

    # Data
    labels = [
        "All filtered posts with targets None or Women",
        "Filtered posts with target Women",
    ]
    harmful_counts = [
        all_posts["label_1"],
        harmful_posts["label_1"],
    ]
    non_harmful_counts = [
        all_posts["label_0"],
        harmful_posts["label_0"],
    ]

    x = np.arange(len(labels))
    width = 0.35

    fig, ax = plt.subplots(figsize=(8, 5))

    ax.bar(
        x - width / 2,
        harmful_counts,
        width,
        label="Harmful tokens",
        color=cmap(0.7),
    )
    ax.bar(
        x + width / 2,
        non_harmful_counts,
        width,
        label="Non-harmful tokens",
        color=cmap(0.3),
    )

    ax.set_ylabel("Number of tokens")
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.legend()

    ax.set_title("Token-level label distribution in the filtered dataset")

    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    plt.tight_layout()
    plt.savefig(PLOTS_DIR / "label_statistics.png", dpi=300)
