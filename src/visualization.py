import json
import matplotlib.pyplot as plt
from src.config import RESULTS_DIR, PLOTS_DIR
from pypalettes import load_cmap


cmap = load_cmap("hotpink")


def visualize():
    visualize_target_counts()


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
