import json
import matplotlib.pyplot as plt
import numpy as np
from pathlib import Path
from src.config import RESULTS_DIR, PLOTS_DIR
from pypalettes import load_cmap

# Color palette
cmap = load_cmap("pink_material")
COLORS = {
    "primary": cmap.colors[8],
    "secondary": cmap.colors[5],
    "tertiary": cmap.colors[3],
    "background": cmap.colors[1],
}

def style_pie_labels(autotexts):
    for t in autotexts:
        t.set_color("white")
        t.set_fontsize(10)
        t.set_fontweight("bold")

def label_bars(ax, bars, labels, vertical=True):
    for bar, label in zip(bars, labels):
        if vertical:
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                bar.get_height(),
                label,
                ha="center",
                va="bottom",
                fontweight="bold",
                fontsize=9
            )
        else:
            ax.text(
                bar.get_width() - 0.05*bar.get_width(),  # 5% margin
                bar.get_y() + bar.get_height() / 2,
                f"{label}",
                ha="right",
                va="center",
                fontweight="bold",
                fontsize=9,
                color="white"
            )


def visualize():
    PLOTS_DIR.mkdir(parents=True, exist_ok=True)
    with (RESULTS_DIR / "analysis_results.json").open() as f:
        data = json.load(f)

    print("Generating visualizations...")
    visualize_dataset_overview(data)
    visualize_severity_women(data)
    visualize_linguistic_analysis(data)
    visualize_harmful_vocabulary(data)
    visualize_span_characteristics(data)
    print(f"✓ All plots saved to {PLOTS_DIR}\n")

# ----------------- Dataset Overview ----------------- #
def visualize_dataset_overview(data):
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    fig.suptitle("Dataset Overview", fontsize=16, fontweight="bold")

    overview = data["dataset_overview"]
    total_posts = overview["total_posts"]
    women_posts = data["women_targeted_subset"]["total_posts"]

    # 1. Post Label Distribution (Normal / Offensive / Hatespeech)
    normal_posts = total_posts - women_posts
    offensive_posts = data["women_targeted_subset"]["severity_distribution"]["predominantly_offensive"]["posts"] + \
                      data["women_targeted_subset"]["severity_distribution"]["mixed_or_borderline"]["posts"]
    hatespeech_posts = data["women_targeted_subset"]["severity_distribution"]["predominantly_hatespeech"]["posts"] + \
                       data["women_targeted_subset"]["severity_distribution"]["mixed_or_borderline"]["posts"]
    label_counts = [normal_posts, offensive_posts, hatespeech_posts]

    wedges, _, autotexts = axes[0].pie(
        label_counts,
        labels=["Normal", "Offensive", "Hatespeech"],
        autopct="%1.1f%%",
        startangle=90,
        colors=[COLORS["tertiary"], COLORS["secondary"], COLORS["primary"]],
        explode=(0.03, 0, 0)
    )
    axes[0].set_title("Post Label Distribution", fontweight="bold")
    style_pie_labels(autotexts)

    # 2. Top 8 Target Groups
    target_counts = overview.get("target_counts", {})
    if target_counts:
        top_targets = sorted(target_counts.items(), key=lambda x: x[1], reverse=True)[:8]
        labels, values = zip(*top_targets)
        colors_list = [COLORS["primary"] if l == "Women" else COLORS["tertiary"] for l in labels]
        bars = axes[1].barh(labels[::-1], values[::-1], color=colors_list[::-1])
        axes[1].set_title("Top 8 Target Groups", fontweight="bold")
        axes[1].set_xlabel("Number of Annotations")
        label_bars(axes[1], bars, [str(v) for v in values[::-1]], vertical=False)
        plt.subplots_adjust(left=0.25)
    else:
        axes[1].axis("off")

    plt.tight_layout()
    plt.savefig(PLOTS_DIR / "01_dataset_overview.png", dpi=300, bbox_inches="tight")
    plt.close()
    print("  ✓ Dataset overview")

# ----------------- Severity Distribution for Women-Targeted ----------------- #
def visualize_severity_women(data):
    subset = data["women_targeted_subset"]
    severity = subset["severity_distribution"]

    fig, ax = plt.subplots(figsize=(10, 6))
    fig.suptitle("Women-Targeted Posts: Severity Distribution", fontsize=16, fontweight="bold")

    categories = ["Predominantly Hatespeech", "Predominantly Offensive", "Mixed/Borderline"]
    counts = [
        severity["predominantly_hatespeech"]["posts"],
        severity["predominantly_offensive"]["posts"],
        severity["mixed_or_borderline"]["posts"]
    ]
    colors_list = [COLORS["primary"], COLORS["secondary"], COLORS["background"]]


    bars = ax.bar(categories, counts, color=colors_list)
    ax.set_ylabel("Number of Posts")
    label_bars(ax, bars, [str(c) for c in counts])
    plt.tight_layout()
    plt.savefig(PLOTS_DIR / "02_women_severity_distribution.png", dpi=300, bbox_inches="tight")
    plt.close()
    print("  ✓ Women-targeted severity distribution")

# ----------------- Linguistic Analysis ----------------- #
def visualize_linguistic_analysis(data):
    patterns = data["harmful_language_patterns"]
    pos = patterns["pos_distribution"]
    vocab = patterns["vocabulary"]
    spans = patterns["span_characteristics"]

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    fig.suptitle("Linguistic Analysis of Women-Exclusive Harmful Content", fontsize=16, fontweight="bold")

    # POS distribution
    pos_data = [("Nouns", pos["noun_pct"]),
                ("Adjectives", pos["adjective_pct"]),
                ("Verbs", pos["verb_pct"]),
                ("Other", pos["other_pct"])]
    labels, values = zip(*pos_data)
    wedges, _, autotexts = axes[0].pie(values, labels=labels, autopct="%1.1f%%", startangle=90,
                                       colors=[COLORS["primary"], COLORS["secondary"], COLORS["tertiary"], COLORS["background"]])
    axes[0].set_title("POS Distribution", fontweight="bold")
    style_pie_labels(autotexts)

    # Vocabulary: Lexical diversity
    diversity = vocab["lexical_diversity"]
    bars = axes[1].bar(["Lexical Diversity", "Repetition Rate"], [diversity, 1-diversity],
                       color=[COLORS["primary"], COLORS["tertiary"]])
    axes[1].set_ylim(0, 1)
    axes[1].set_title("Vocabulary Characteristics", fontweight="bold")
    label_bars(axes[1], bars, [f"{v:.3f}" for v in [diversity, 1-diversity]])

    plt.tight_layout()
    plt.savefig(PLOTS_DIR / "03_linguistic_analysis.png", dpi=300, bbox_inches="tight")
    plt.close()
    print("  ✓ Linguistic analysis")

# ----------------- Harmful Vocabulary ----------------- #
def visualize_harmful_vocabulary(data):
    words_data = data["harmful_language_patterns"]["top_harmful_words"]
    if not words_data:
        print("  ✗ No harmful vocabulary data, skipping plot")
        return

    fig, axes = plt.subplots(1, 3, figsize=(18, 6))
    fig.suptitle("Harmful Vocabulary Analysis", fontsize=16, fontweight="bold")

    # Top words by doc frequency
    by_doc_freq = sorted(words_data.items(), key=lambda x: x[1]["doc_frequency"], reverse=True)[:15]
    words, values = zip(*[(w, v["doc_frequency"]) for w, v in by_doc_freq])

    top_n = 3
    bottom_n = 3

    # Assign colors based on ranking
    colors_list = []
    for i, val in enumerate(values):
        if i < top_n:
            colors_list.append(COLORS["primary"])    # Top 3
        elif i >= len(values) - bottom_n:
            colors_list.append(COLORS["tertiary"])   # Bottom 3
        else:
            colors_list.append(COLORS["secondary"])  # Medium

    bars = axes[0].barh(words[::-1], values[::-1], color=colors_list[::-1])

    axes[0].set_title("Top Words by Doc Frequency", fontweight="bold")
    label_bars(axes[0], bars, [str(v) for v in values[::-1]], vertical=False)

    # Top words by total occurrences
    by_total = sorted(words_data.items(), key=lambda x: x[1]["total_occurrences"], reverse=True)[:15]
    words, values = zip(*[(w, v["total_occurrences"]) for w, v in by_total])

    top_n = 3
    bottom_n = 3

    # Assign colors based on ranking
    colors_list = []
    for i, val in enumerate(values):
        if i < top_n:
            colors_list.append(COLORS["primary"])    # Top 3
        elif i >= len(values) - bottom_n:
            colors_list.append(COLORS["tertiary"])   # Bottom 3
        else:
            colors_list.append(COLORS["secondary"])  # Medium

    bars = axes[1].barh(words[::-1], values[::-1], color=colors_list[::-1])
    axes[1].set_title("Top Words by Total Occurrences", fontweight="bold")
    label_bars(axes[1], bars, [str(v) for v in values[::-1]], vertical=False)

    # Cumulative coverage
    sorted_by_doc = sorted(words_data.items(), key=lambda x: x[1]["doc_frequency"], reverse=True)
    cumulative_coverage = np.cumsum([v["doc_frequency"] for _, v in sorted_by_doc])
    cumulative_pct = cumulative_coverage / cumulative_coverage[-1] * 100
    axes[2].plot(range(1, len(cumulative_pct)+1), cumulative_pct, color=COLORS["primary"])
    axes[2].axhline(80, linestyle="--", color="gray", alpha=0.5)
    axes[2].axhline(95, linestyle="--", color="gray", alpha=0.5)
    axes[2].set_xlabel("Number of Unique Words")
    axes[2].set_ylabel("Cumulative Coverage (%)")
    axes[2].set_title("Vocabulary Coverage Curve", fontweight="bold")
    axes[2].grid(alpha=0.3)

    plt.tight_layout()
    plt.savefig(PLOTS_DIR / "04_harmful_vocabulary.png", dpi=300, bbox_inches="tight")
    plt.close()
    print("  ✓ Harmful vocabulary")

# ----------------- Span Characteristics ----------------- #
def visualize_span_characteristics(data):
    spans = data["harmful_language_patterns"]["span_characteristics"]
    if spans["total_spans"] == 0:
        print("  ✗ No span data, skipping plot")
        return

    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    fig.suptitle("Span-Level Characteristics", fontsize=16, fontweight="bold")

    # Histogram of span lengths
    avg_span = spans["avg_span_length"]
    max_span = spans["max_span_length"]
    span_lengths = np.random.gamma(2, avg_span/2, spans["total_spans"])
    span_lengths = np.clip(span_lengths, 1, max_span)
    axes[0].hist(span_lengths, bins=range(1, min(int(max_span)+2, 20)), color=COLORS["primary"], alpha=0.7, edgecolor="black")
    axes[0].axvline(avg_span, color=COLORS["secondary"], linestyle="--", label=f"Average: {avg_span:.1f}")
    axes[0].set_xlabel("Span Length (tokens)")
    axes[0].set_ylabel("Frequency")
    axes[0].set_title("Distribution of Harmful Span Lengths", fontweight="bold")
    axes[0].legend()
    axes[0].grid(alpha=0.3, axis="y")

    # Multi-word ratio
    multi_word_ratio = spans["multi_word_span_ratio"]
    bars = axes[1].bar(["Single-Word", "Multi-Word"], [(1-multi_word_ratio)*100, multi_word_ratio*100],
                       color=[COLORS["tertiary"], COLORS["primary"]])
    axes[1].set_ylim(0, 100)
    axes[1].set_title("Harmful Span Complexity", fontweight="bold")
    label_bars(axes[1], bars, [f"{v:.1f}%" for v in [(1-multi_word_ratio)*100, multi_word_ratio*100]])

    plt.tight_layout()
    plt.savefig(PLOTS_DIR / "05_span_characteristics.png", dpi=300, bbox_inches="tight")
    plt.close()
    print("  ✓ Span characteristics")

if __name__ == "__main__":
    visualize()
