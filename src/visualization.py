import json
from collections import defaultdict

import matplotlib.pyplot as plt
import numpy as np
from pathlib import Path
from src.config import RESULTS_DIR, RESULTS_DIR_TASK_1, PLOTS_DIR
from pypalettes import load_cmap


# =====================================================
# Global settings
# =====================================================

cmap = load_cmap("pink_material")

COLORS = {
    "primary": cmap.colors[8],
    "secondary": cmap.colors[5],
    "tertiary": cmap.colors[3],
    "quaternary": cmap.colors[1],
}

TEXT_COLOR = "white"


def visualize():
    PLOTS_DIR.mkdir(parents=True, exist_ok=True)
    with (RESULTS_DIR / "analysis_results.json").open() as f:
        data = json.load(f)

    # Data Analysis Visualizations
    visualize_dataset_overview(data)
    visualize_harmful_vs_non_harmful(data)
    visualize_subset_vs_rest(data)
    visualize_annotator_agreement(data)
    visualize_women_harmful_vocabulary(data)
    visualize_rationale_word_agreement(data)

    # Task 1 Visualizations
    plot_hyperparameter_search_results()
    plot_hyperparameter_search_results(add_labels=True)
    plot_thresholds()
    plot_test_results()
    plot_test_results(add_labels=True)
    plot_test_cm()
    plot_annotator_agreement()
    plot_model_vs_annotators()

    # Task 2 Visualizations
    plot_task_2_results()


# =====================================================
# Data Analysis Visualizations
# =====================================================

# Utilities


def load_analysis_results():
    """Load analysis_results.json once."""
    analysis_file = RESULTS_DIR / "analysis_results.json"
    with analysis_file.open("r", encoding="utf-8") as f:
        return json.load(f)


def save_and_close(fig, filename):
    """Save figure to analysis_plots subfolder and close."""
    folder = PLOTS_DIR / "analysis_plots"
    folder.mkdir(parents=True, exist_ok=True)
    output_path = folder / filename
    fig.tight_layout()
    fig.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"✓ Saved {output_path}")


def style_pie_labels(autotexts):
    """Style pie chart percentage labels."""
    for txt in autotexts:
        txt.set_color(TEXT_COLOR)
        txt.set_fontweight("bold")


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
                fontsize=9,
            )
        else:
            ax.text(
                bar.get_width() - 0.05 * bar.get_width(),  # 5% margin
                bar.get_y() + bar.get_height() / 2,
                f"{label}",
                ha="right",
                va="center",
                fontweight="bold",
                fontsize=9,
                color="white",
            )


# -----------------------------
# Visualizations
# -----------------------------


# ----------------- Dataset Overview ----------------- #
def visualize_dataset_overview(data):
    """Combined pie + bar chart for dataset overview."""
    overview = data["dataset_overview"]
    total_posts = overview["total_posts"]
    severity = overview["post_severity_distribution"]

    # Pie chart: post severity
    severity_labels = ["Normal", "Pred. Offensive", "Pred. Hatespeech", "Mixed"]
    severity_counts = [
        severity["normal"],
        severity["predominantly_offensive"],
        severity["predominantly_hatespeech"],
        severity["mixed"],
    ]
    severity_colors = [
        COLORS["quaternary"],  # normal
        COLORS["secondary"],  # pred_offensive
        COLORS["primary"],  # pred_hatespeech
        COLORS["tertiary"],  # mixed
    ]

    # Horizontal bar chart: top 8 target groups
    target_counts = overview.get("annotation_level_target_counts", {})
    top_targets = sorted(target_counts.items(), key=lambda x: x[1], reverse=True)[:8]
    if top_targets:
        target_labels, target_values = zip(*top_targets)
        target_colors = [
            COLORS["primary"] if lbl == "Women" else COLORS["tertiary"]
            for lbl in target_labels
        ]
    else:
        target_labels, target_values, target_colors = [], [], []

    # Plot
    fig, axes = plt.subplots(1, 2, figsize=(16, 7))
    fig.suptitle("HateXplain Dataset Overview", fontsize=18, fontweight="bold")

    # Pie chart
    wedges, texts, autotexts = axes[0].pie(
        severity_counts,
        labels=severity_labels,
        autopct="%1.1f%%",
        startangle=90,
        colors=severity_colors,
        explode=(0.03, 0, 0, 0),
    )
    axes[0].set_title("Post Severity Distribution", fontweight="bold")
    style_pie_labels(autotexts)

    # Bar chart (top 8 targets)
    bars = axes[1].barh(range(len(target_labels)), target_values, color=target_colors)
    axes[1].invert_yaxis()  # highest bar on top
    axes[1].set_yticks(range(len(target_labels)))
    axes[1].set_yticklabels(target_labels)
    axes[1].set_title("Top 8 Annotation Target Groups", fontweight="bold")
    axes[1].set_xlabel("Annotation Count")
    label_bars(axes[1], bars, labels=[str(v) for v in target_values], vertical=False)

    plt.subplots_adjust(left=0.25)
    save_and_close(fig, "dataset_overview.png")


# ----------------- Harmful vs Non-Harmful ----------------- #
def visualize_harmful_vs_non_harmful(data):
    """Bar chart: harmful vs non-harmful posts in Women/None subset."""
    subset = data["filtered_subset"]["harmfulness_breakdown"]

    labels = ["Harmful", "Non-harmful"]
    counts = [subset["harmful_posts"], subset["non_harmful_posts"]]

    fig, ax = plt.subplots(figsize=(6, 5))
    bars = ax.bar(labels, counts, color=[COLORS["primary"], COLORS["tertiary"]])
    ax.set_title(
        "Harmful vs Non-Harmful Posts\n(Cleaned Women/None Subset)", fontweight="bold"
    )
    ax.set_ylabel("Number of Posts")
    label_bars(ax, bars, labels=[str(c) for c in counts], vertical=True)
    save_and_close(fig, "harmful_vs_non_harmful.png")


# ----------------- Subset vs Rest ----------------- #
def visualize_subset_vs_rest(data):
    """Bar chart: Cleaned Women/None subset vs rest of dataset."""
    total_posts = data["dataset_overview"]["total_posts"]
    filtered_posts = data["filtered_subset"]["data_quality_and_cleaning"][
        "cleaned_dataset_size"
    ]
    subset = data["filtered_subset"]["target_breakdown"]

    women_posts = subset["posts_with_women_target"]
    none_posts = subset["posts_with_none_target"]
    other_posts = total_posts - filtered_posts

    labels = [
        "Posts with ≥1 Women target",
        "Posts with only None targets",
        "All other posts",
    ]
    counts = [women_posts, none_posts, other_posts]

    fig, ax = plt.subplots(figsize=(8, 5))
    bars = ax.bar(
        labels,
        counts,
        color=[COLORS["primary"], COLORS["secondary"], COLORS["tertiary"]],
    )
    ax.set_title("Women/None Subset in Context of Full Dataset", fontweight="bold")
    ax.set_ylabel("Number of Posts")
    label_bars(ax, bars, labels=[str(c) for c in counts], vertical=True)
    save_and_close(fig, "subset_vs_rest_dataset.png")


# ----------------- Annotator Agreement ----------------- #
def visualize_annotator_agreement(data):
    """Bar chart showing annotator agreement for Women/None-only posts."""
    agreement = data["filtered_subset"]["annotator_agreement"].get(
        "target_agreement", {}
    )

    labels = [
        "All annotators: Women",
        "Two annotators: Women",
        "One annotator: Women",
        # "All annotators: None"
    ]
    counts = [
        agreement.get("all_women", 0),
        agreement.get("two_women", 0),
        agreement.get("one_women", 0),
        # agreement.get("all_none", 0)
    ]

    fig, ax = plt.subplots(figsize=(8, 5))
    bars = ax.barh(
        labels,
        counts,
        color=[COLORS["primary"], COLORS["secondary"], COLORS["tertiary"]],
    )
    ax.invert_yaxis()  # highest bar on top
    ax.set_xlabel("Number of Posts")
    ax.set_title(
        "Annotator Agreement on Target\n(Women/None-only subset)", fontweight="bold"
    )
    label_bars(ax, bars, labels=[str(c) for c in counts], vertical=False)

    save_and_close(fig, "target_agreement.png")


# ----------------- Harmful Vocabulary ----------------- #
def visualize_women_harmful_vocabulary(data):
    """Three-panel vocabulary analysis for women-targeted harmful posts."""
    vocab_data = data["women_targeted_harmful_posts"]["vocabulary_statistics"]

    # Extract top words data
    top_by_doc_freq = vocab_data["top_20_keywords_by_document_frequency"][:15]
    top_by_occurrence = vocab_data["top_20_keywords_by_occurrence"][:15]

    if not top_by_doc_freq or not top_by_occurrence:
        print("⚠ No vocabulary data available")
        return

    fig, axes = plt.subplots(1, 3, figsize=(18, 6))
    fig.suptitle(
        "Women-Targeted Harmful Vocabulary Analysis", fontsize=16, fontweight="bold"
    )

    # Panel 1: Top words by document frequency
    words_doc, values_doc = zip(*top_by_doc_freq)

    top_n = 3
    bottom_n = 3
    colors_list = []
    for i in range(len(values_doc)):
        if i < top_n:
            colors_list.append(COLORS["primary"])  # Top 3
        elif i >= len(values_doc) - bottom_n:
            colors_list.append(COLORS["tertiary"])  # Bottom 3
        else:
            colors_list.append(COLORS["secondary"])  # Medium

    bars = axes[0].barh(words_doc[::-1], values_doc[::-1], color=colors_list[::-1])
    axes[0].set_title("Top Words by Document Frequency", fontweight="bold")
    axes[0].set_xlabel("Number of Posts")
    label_bars(axes[0], bars, [str(v) for v in values_doc[::-1]], vertical=False)

    # Panel 2: Top words by total occurrences
    words_occ, values_occ = zip(*top_by_occurrence)

    colors_list = []
    for i in range(len(values_occ)):
        if i < top_n:
            colors_list.append(COLORS["primary"])  # Top 3
        elif i >= len(values_occ) - bottom_n:
            colors_list.append(COLORS["tertiary"])  # Bottom 3
        else:
            colors_list.append(COLORS["secondary"])  # Medium

    bars = axes[1].barh(words_occ[::-1], values_occ[::-1], color=colors_list[::-1])
    axes[1].set_title("Top Words by Total Occurrences", fontweight="bold")
    axes[1].set_xlabel("Total Occurrences")
    label_bars(axes[1], bars, [str(v) for v in values_occ[::-1]], vertical=False)

    # Panel 3: Cumulative coverage curve
    # Use all 20 keywords for coverage calculation
    all_doc_freq = vocab_data["top_20_keywords_by_document_frequency"]
    if all_doc_freq:
        doc_frequencies = [freq for _, freq in all_doc_freq]
        cumulative_coverage = np.cumsum(doc_frequencies)
        total_posts = data["women_targeted_harmful_posts"]["total_posts"]
        cumulative_pct = (cumulative_coverage / total_posts) * 100

        axes[2].plot(
            range(1, len(cumulative_pct) + 1),
            cumulative_pct,
            color=COLORS["primary"],
            linewidth=2,
        )
        axes[2].axhline(80, linestyle="--", color="gray", alpha=0.5, label="80%")
        axes[2].axhline(95, linestyle="--", color="gray", alpha=0.5, label="95%")
        axes[2].set_xlabel("Number of Unique Keywords")
        axes[2].set_ylabel("Coverage of Harmful Posts (%)")
        axes[2].set_title("Vocabulary Coverage Curve", fontweight="bold")
        axes[2].grid(alpha=0.3)
        axes[2].legend(loc="lower right")

        # Add text annotation for lexical diversity
        lexical_div = vocab_data["lexical_diversity"]
        axes[2].text(
            0.05,
            0.95,
            f"Lexical Diversity: {lexical_div}",
            transform=axes[2].transAxes,
            fontsize=10,
            verticalalignment="top",
            bbox=dict(boxstyle="round", facecolor="wheat", alpha=0.5),
        )

    save_and_close(fig, "women_harmful_vocabulary.png")


# ----------------- Rationale Word Agreement ----------------- #
def visualize_rationale_word_agreement(data):
    """Bar chart showing word-level agreement on rationale annotations for Women/None subset."""
    rationale = (
        data["filtered_subset"]["annotator_agreement"]
        .get("rationale_word_agreement", {})
        .get("counts", {})
    )

    labels = [
        # "All Zero",
        "Two Zero / One One",
        "One Zero / Two One",
        "All One",
    ]
    counts = [
        #  rationale.get("all_zero", 0),
        rationale.get("two_zero_one", 0),
        rationale.get("one_zero_two", 0),
        rationale.get("all_one", 0),
    ]

    fig, ax = plt.subplots(figsize=(8, 5))
    bars = ax.bar(
        labels,
        counts,
        color=[COLORS["primary"], COLORS["secondary"], COLORS["tertiary"]],
    )
    ax.set_title(
        "Annotator Agreement on Rationale Word-Level\n(Women/None-only subset)",
        fontweight="bold",
    )
    ax.set_ylabel("Number of Words")
    label_bars(ax, bars, labels=[str(c) for c in counts], vertical=True)

    save_and_close(fig, "rationale_word_agreement.png")


# =====================================================
# Task 1
# =====================================================


def plot_hyperparameter_search_results(add_labels=False):
    models = ["BERT", "ToxicBERT", "HateBERT"]

    id_to_model = {
        **{i: "BERT" for i in range(0, 4)},
        **{i: "ToxicBERT" for i in range(4, 8)},
        **{i: "HateBERT" for i in range(8, 12)},
    }

    scores_ul_lr = defaultdict(lambda: defaultdict(list))
    scores_agg = defaultdict(lambda: defaultdict(list))

    for exp_id in range(12):
        model = id_to_model[exp_id]
        metrics_path = RESULTS_DIR_TASK_1 / f"exp_{exp_id}" / "val" / "metrics.json"

        with metrics_path.open() as f:
            metrics = json.load(f)

        for entry in metrics["all_results"]:
            params = entry["params"]
            score = entry["val_score"]

            scores_ul_lr[model][(params["unfreeze_layers"], params["lr"])].append(score)
            scores_agg[model][params["aggregation"]].append(score)

    def add_bar_labels(ax, bars, fmt="{:.3f}", fontsize=8, pad=2):
        for bar in bars:
            height = bar.get_height()
            ax.annotate(
                fmt.format(height),
                xy=(bar.get_x() + bar.get_width() / 2, height),
                xytext=(0, pad),
                textcoords="offset points",
                ha="center",
                va="bottom",
                fontsize=fontsize,
            )

    # Plot A: Unfreeze layers / learning rate (grouped)
    combos = sorted(next(iter(scores_ul_lr.values())).keys())
    x = np.arange(len(combos))
    width = 0.25

    colors = cmap(np.linspace(0.35, 0.85, len(models)))

    fig, ax = plt.subplots(figsize=(11.5, 4.5))

    for i, model in enumerate(models):
        means = [np.mean(scores_ul_lr[model][combo]) for combo in combos]
        bars = ax.bar(
            x + i * width,
            means,
            width,
            label=model,
            color=colors[i],
        )
        if add_labels:
            add_bar_labels(ax, bars, fontsize=8)

    labels = [f"UL={ul}, LR={lr:.0e}" for ul, lr in combos]
    ax.set_xticks(x + width)
    ax.set_xticklabels(labels, rotation=45, ha="right")
    ax.set_ylabel("Validation Score")
    ax.legend()
    fig.tight_layout()

    fig.savefig(
        PLOTS_DIR / f"grouped_ul_lr{'_labels' if add_labels else ''}.png", dpi=150
    )
    plt.close(fig)

    # Plot B: Aggregation method (grouped)
    aggs = sorted(next(iter(scores_agg.values())).keys())
    x = np.arange(len(aggs))

    fig, ax = plt.subplots(figsize=(6, 4))

    for i, model in enumerate(models):
        means = [np.mean(scores_agg[model][agg]) for agg in aggs]
        bars = ax.bar(
            x + i * width,
            means,
            width,
            label=model,
            color=colors[i],
        )
        if add_labels:
            add_bar_labels(ax, bars, fontsize=8)

    ax.set_xticks(x + width)
    ax.set_xticklabels(aggs)
    ax.set_ylabel("Validation Score")
    ax.legend(loc="upper left")
    fig.tight_layout()

    suffix = "_labeled" if add_labels else ""

    fig.savefig(PLOTS_DIR / f"grouped_aggregation{suffix}.png", dpi=150)
    plt.close(fig)


def plot_thresholds():
    models = ["BERT", "ToxicBERT", "HateBERT"]
    ng_keep_probs = [0.3, 0.4, 0.5, 0.6]

    id_to_model = {
        **{i: "BERT" for i in range(0, 4)},
        **{i: "ToxicBERT" for i in range(4, 8)},
        **{i: "HateBERT" for i in range(8, 12)},
    }

    id_to_ng = {
        0: 0.3,
        1: 0.4,
        2: 0.5,
        3: 0.6,
        4: 0.3,
        5: 0.4,
        6: 0.5,
        7: 0.6,
        8: 0.3,
        9: 0.4,
        10: 0.5,
        11: 0.6,
    }

    linestyles = {
        0.3: "-",
        0.4: "--",
        0.5: "-.",
        0.6: ":",
    }

    model_colors = {model: cmap(val) for model, val in zip(models, [0.4, 0.6, 0.8])}

    fig, axes = plt.subplots(1, 3, figsize=(12, 5.5), sharex=True, sharey=True)

    for ax, model in zip(axes, models):
        for exp_id in range(12):
            if id_to_model[exp_id] != model:
                continue

            ng = id_to_ng[exp_id]
            threshold_file = RESULTS_DIR_TASK_1 / f"exp_{exp_id}" / "threshold.txt"

            thresholds, f1s = [], []
            with threshold_file.open() as f:
                for line in f:
                    left, right = line.strip().split("|")
                    thresholds.append(float(left.split("=")[1]))
                    f1s.append(float(right.split("=")[1]))

            thresholds = np.array(thresholds)
            f1s = np.array(f1s)

            ax.plot(
                thresholds,
                f1s,
                color=model_colors[model],
                linestyle=linestyles[ng],
                linewidth=2,
                alpha=0.9,
            )

            best_idx = np.argmax(f1s)
            ax.plot(
                thresholds[best_idx],
                f1s[best_idx],
                marker="o",
                markersize=6,
                color=model_colors[model],
                zorder=5,
            )

        ax.set_title(model)
        ax.set_xlabel("Threshold")
        ax.grid(True, linestyle="--", alpha=0.3)

    axes[0].set_ylabel("Validation Hard F1")
    axes[0].set_ylim(0.27, 0.49)

    legend_handles = [
        plt.Line2D(
            [0],
            [0],
            color="black",
            linestyle=linestyles[ng],
            linewidth=2,
            label=f"ng={ng}",
        )
        for ng in ng_keep_probs
    ]

    fig.legend(
        handles=legend_handles,
        title="ng_keep_prob",
        loc="lower center",
        ncol=4,
        frameon=True,
    )

    fig.tight_layout(rect=[0, 0.12, 1, 0.95])
    fig.savefig(PLOTS_DIR / "thresholds_subplots.png", dpi=150)
    plt.close(fig)


def plot_test_results(add_labels=False):
    model_groups = {
        "BERT": [0, 1, 2, 3],
        "ToxicBERT": [4, 5, 6, 7],
        "HateBERT": [8, 9, 10, 11],
    }

    metrics_to_plot = ["precision", "recall", "f1", "accuracy"]
    best_results = {}

    for model, ids in model_groups.items():
        best_f1 = -1.0
        best_metrics = None

        for exp_id in ids:
            metrics_path = RESULTS_DIR / "task_1" / f"exp_{exp_id}" / "metrics.json"
            with metrics_path.open() as f:
                metrics = json.load(f)

            if metrics["f1"] > best_f1:
                best_f1 = metrics["f1"]
                best_metrics = metrics

        best_results[model] = best_metrics

    x = np.arange(len(metrics_to_plot))
    width = 0.25
    colors = cmap(np.linspace(0.3, 0.8, len(best_results)))

    fig, ax = plt.subplots(figsize=(8, 4))

    for i, ((model, metrics), color) in enumerate(zip(best_results.items(), colors)):
        values = [metrics[m] for m in metrics_to_plot]
        bars = ax.bar(
            x + i * width,
            values,
            width,
            label=model,
            color=color,
        )

        if add_labels:
            for bar in bars:
                height = bar.get_height()
                ax.annotate(
                    f"{height:.3f}",
                    xy=(bar.get_x() + bar.get_width() / 2, height),
                    xytext=(0, 2),
                    textcoords="offset points",
                    ha="center",
                    va="bottom",
                    fontsize=8,
                )

    ax.set_xticks(x + width)
    ax.set_xticklabels(metrics_to_plot)
    ax.set_ylabel("Score")
    ax.set_ylim(0, 1)
    ax.legend()

    fig.tight_layout()

    suffix = "_labeled" if add_labels else ""
    fig.savefig(
        PLOTS_DIR / f"test_results_metrics{suffix}.png",
        dpi=150,
    )
    plt.close(fig)


def plot_test_cm():
    model_groups = {
        "BERT": [0, 1, 2, 3],
        "ToxicBERT": [4, 5, 6, 7],
        "HateBERT": [8, 9, 10, 11],
    }

    best_results = {}

    for model, ids in model_groups.items():
        best_f1 = -1.0
        best_metrics = None

        for exp_id in ids:
            metrics_path = RESULTS_DIR / "task_1" / f"exp_{exp_id}" / "metrics.json"
            with metrics_path.open() as f:
                metrics = json.load(f)

            if metrics["f1"] > best_f1:
                best_f1 = metrics["f1"]
                best_metrics = metrics

        best_results[model] = best_metrics

    fig, axes = plt.subplots(1, 3, figsize=(12, 4))

    for ax, (model, m) in zip(axes, best_results.items()):
        cm = np.array([[m["tn"], m["fp"]], [m["fn"], m["tp"]]])
        ax.imshow(cm, cmap=cmap)

        for i in range(2):
            for j in range(2):
                ax.text(j, i, cm[i, j], ha="center", va="center")

        ax.set_title(model)
        ax.set_xlabel("Predicted")
        ax.set_ylabel("True")
        ax.set_xticks([0, 1])
        ax.set_yticks([0, 1])
        ax.set_xticklabels(["Neg", "Pos"])
        ax.set_yticklabels(["Neg", "Pos"])

    fig.subplots_adjust(top=0.85, bottom=0.15, wspace=0.25)
    fig.savefig(PLOTS_DIR / "test_confusion_matrices.png", dpi=150)
    plt.close(fig)


def plot_annotator_agreement():
    with open(RESULTS_DIR / "task_1" / "exp_0" / "true_pred.json") as f:
        data = json.load(f)

    # Collect all soft labels
    all_gt = []
    for sent in data:
        all_gt.extend(sent["annotator_preds_not_thresholded"])

    all_gt = np.array(all_gt)

    # Define bins explicitly
    bins = {
        0.0: np.sum(all_gt < 0.01),
        0.33: np.sum((all_gt >= 0.01) & (all_gt < 0.5)),
        0.66: np.sum((all_gt >= 0.5) & (all_gt < 0.99)),
        1.0: np.sum(all_gt >= 0.99),
    }

    x = np.array(list(bins.keys()))
    counts = np.array(list(bins.values()))

    plt.figure(figsize=(6, 4))

    bar_width = 0.15  # equal width for all bars
    colors = cmap(np.linspace(0.3, 0.8, len(x)))

    plt.bar(
        x,
        counts,
        width=bar_width,
        color=colors,
        align="center",
    )

    plt.yscale("log")
    plt.minorticks_off()

    plt.xticks(
        x,
        ["0.0", "0.33", "0.66", "1.0"],
    )

    plt.xlabel("Annotator Agreement (Soft Label)")
    plt.ylabel("Token Count (log scale)")

    plt.tight_layout()
    plt.savefig(PLOTS_DIR / "annotator_agreement.png", dpi=150)
    plt.close()


def plot_model_vs_annotators():

    with open(RESULTS_DIR / "task_1" / "exp_0" / "true_pred.json") as f:
        data = json.load(f)

    groups = {
        "0.0": [],
        "0.33": [],
        "0.66": [],
        "1.0": [],
    }

    for sent in data:
        gt = sent["annotator_preds_not_thresholded"]
        pred = sent["model_preds_not_thresholded"]

        for g, p in zip(gt, pred):
            if g < 0.01:
                groups["0.0"].append(p)
            elif abs(g - 0.33) < 0.05:
                groups["0.33"].append(p)
            elif abs(g - 0.66) < 0.05:
                groups["0.66"].append(p)
            elif g > 0.99:
                groups["1.0"].append(p)

    data_to_plot = [groups[k] for k in ["0.0", "0.33", "0.66", "1.0"]]

    plt.figure(figsize=(7, 4))
    bp = plt.boxplot(
        data_to_plot,
        tick_labels=["0.0", "0.33", "0.66", "1.0"],
        showfliers=False,
        patch_artist=True,
        medianprops=dict(color="white", linewidth=2),
        whiskerprops=dict(color="black", linewidth=1.5),
        capprops=dict(color="black", linewidth=1.5),
    )

    # Color boxes
    for box, c in zip(bp["boxes"], cmap(np.linspace(0.3, 0.8, 4))):
        box.set_facecolor(c)

    plt.xlabel("Annotator Agreement (Soft Label)")
    plt.ylabel("Model Predicted Probability")

    plt.tight_layout()
    plt.savefig(PLOTS_DIR / "model_vs_annotators.png", dpi=150)
    plt.close()


# =====================================================
# Task 2
# =====================================================


def plot_task_2_results():
    """
    Reads all Task 2 metrics and generates a comprehensive set of comparative plots
    focused on the performance on rewritten sentences.
    """
    task_2_dir = RESULTS_DIR / "task_2"

    # IMPORTANT: Update this dictionary with your final experiment IDs and names
    experiments = {
        "T5 Base (Fixed)": 4,
        "BERT MLM (POS)": 2,
        "HateBERT (POS)": 3,
        # "Safe HateBERT": 16, # Add your new model here when you run it
    }

    # --- Load Metrics ---
    # We will load the 'metrics_for_rewritten_only' and 'detoxification_rate'
    all_metrics = {}
    for model_name, exp_id in experiments.items():
        metrics_path = task_2_dir / f"exp_{exp_id}" / "metrics.json"
        if metrics_path.exists():
            with open(metrics_path, "r") as f:
                data = json.load(f)
                metrics_for_model = data.get("metrics_for_rewritten_only", {})
                metrics_for_model.update(data.get("detoxification_rate", {}))
                all_metrics[model_name] = metrics_for_model

    if not all_metrics:
        print("No Task 2 metric files found to visualize.")
        return

    model_names = list(all_metrics.keys())
    num_models = len(model_names)
    x = np.arange(num_models)
    width = 0.35

    # --- Plot 1: Toxicity Comparison (Before vs. After) ---
    original_toxicity = [
        m.get("toxicity", {}).get("original_avg", 0) for m in all_metrics.values()
    ]
    rewritten_toxicity = [
        m.get("toxicity", {}).get("rewritten_avg", 0) for m in all_metrics.values()
    ]

    fig1, ax1 = plt.subplots(figsize=(10, 6))
    bars1 = ax1.bar(
        x - width / 2,
        original_toxicity,
        width,
        label="Original",
        color=COLORS["secondary"],
    )
    bars2 = ax1.bar(
        x + width / 2,
        rewritten_toxicity,
        width,
        label="Rewritten",
        color=COLORS["primary"],
    )

    ax1.set_ylabel("Avg. Toxicity Score (from toxic-bert)")
    ax1.set_title(
        "Toxicity Comparison on Rewritten Sentences", fontweight="bold", fontsize=14
    )
    ax1.set_xticks(x)
    ax1.set_xticklabels(model_names, rotation=10, ha="right")
    ax1.legend()
    ax1.grid(axis="y", linestyle="--", alpha=0.6)
    ax1.set_ylim(0, max(original_toxicity) * 1.15)  # Set y-limit with padding
    label_bars(ax1, bars1, [f"{v:.3f}" for v in original_toxicity])
    label_bars(ax1, bars2, [f"{v:.3f}" for v in rewritten_toxicity])

    fig1.tight_layout()
    plt.savefig(PLOTS_DIR / "task_2_toxicity_comparison.png", dpi=300)
    plt.close(fig1)
    print("Saved Task 2 toxicity comparison plot.")

    # --- Plot 2: Harmfulness Comparison (Before vs. After) ---
    original_harmfulness = [
        m.get("harmfulness", {}).get("original_avg", 0) for m in all_metrics.values()
    ]
    rewritten_harmfulness = [
        m.get("harmfulness", {}).get("rewritten_avg", 0) for m in all_metrics.values()
    ]

    fig2, ax2 = plt.subplots(figsize=(10, 6))
    bars3 = ax2.bar(
        x - width / 2,
        original_harmfulness,
        width,
        label="Original",
        color=COLORS["secondary"],
    )
    bars4 = ax2.bar(
        x + width / 2,
        rewritten_harmfulness,
        width,
        label="Rewritten",
        color=COLORS["primary"],
    )

    ax2.set_ylabel("Avg. Harmfulness Score (from Task 1 Model)")
    ax2.set_title(
        "Harmfulness Comparison on Rewritten Sentences", fontweight="bold", fontsize=14
    )
    ax2.set_xticks(x)
    ax2.set_xticklabels(model_names, rotation=10, ha="right")
    ax2.legend()
    ax2.grid(axis="y", linestyle="--", alpha=0.6)
    ax2.set_ylim(0, max(original_harmfulness) * 1.15)  # Set y-limit with padding
    label_bars(ax2, bars3, [f"{v:.3f}" for v in original_harmfulness])
    label_bars(ax2, bars4, [f"{v:.3f}" for v in rewritten_harmfulness])

    fig2.tight_layout()
    plt.savefig(PLOTS_DIR / "task_2_harmfulness_comparison.png", dpi=300)
    plt.close(fig2)
    print("Saved Task 2 harmfulness comparison plot.")

    # --- Plot 3: Rewrite Reliability (Success Rate) ---
    success_rates = [
        m.get("successful_rewrite_rate", 0) * 100 for m in all_metrics.values()
    ]

    fig3, ax3 = plt.subplots(figsize=(8, 5))
    bars5 = ax3.bar(x, success_rates, color=cmap.colors[:num_models])

    ax3.set_ylabel("Success Rate (%)")
    ax3.set_title("Successful Rewrite Rate", fontweight="bold", fontsize=14)
    ax3.set_xticks(x)
    ax3.set_xticklabels(model_names, rotation=10, ha="right")
    ax3.set_ylim(0, 105)
    ax3.grid(axis="y", linestyle="--", alpha=0.6)
    label_bars(ax3, bars5, [f"{v:.1f}%" for v in success_rates])

    fig3.tight_layout()
    plt.savefig(PLOTS_DIR / "task_2_success_rate.png", dpi=300)
    plt.close(fig3)
    print("Saved Task 2 rewrite success rate plot.")

    # --- Plot 3: Rewrite Reliability (Success Rate) ---
    success_rates = [
        m.get("successful_rewrite_rate", 0) * 100 for m in all_metrics.values()
    ]

    fig3, ax3 = plt.subplots(figsize=(8, 5))
    bars5 = ax3.bar(x, success_rates, color=cmap.colors[:num_models])

    ax3.set_ylabel("Success Rate (%)")
    ax3.set_title("Successful Rewrite Rate", fontweight="bold", fontsize=14)
    ax3.set_xticks(x)
    ax3.set_xticklabels(model_names, rotation=10, ha="right")
    ax3.set_ylim(0, 105)
    ax3.grid(axis="y", linestyle="--", alpha=0.6)
    label_bars(ax3, bars5, [f"{v:.1f}%" for v in success_rates])

    fig3.tight_layout()
    plt.savefig(PLOTS_DIR / "task_2_success_rate.png", dpi=300)
    plt.close(fig3)
    print("Saved Task 2 rewrite success rate plot.")

    # --- Plot 4: Meaning Preservation (Semantic Similarity) ---
    sem_sim = [m.get("semantic_similarity_avg", 0) * 100 for m in all_metrics.values()]

    fig4, ax4 = plt.subplots(figsize=(8, 5))
    bars6 = ax4.bar(x, sem_sim, color=cmap.colors[:num_models])

    ax4.set_ylabel("Average Semantic Similarity (%)")
    ax4.set_title(
        "Meaning Preservation of Rewritten Sentences", fontweight="bold", fontsize=14
    )
    ax4.set_xticks(x)
    ax4.set_xticklabels(model_names, rotation=10, ha="right")
    ax4.set_ylim(0, 105)
    ax4.grid(axis="y", linestyle="--", alpha=0.6)
    label_bars(ax4, bars6, [f"{v:.1f}%" for v in sem_sim])

    fig4.tight_layout()
    plt.savefig(PLOTS_DIR / "task_2_semantic_similarity.png", dpi=300)
    plt.close(fig4)
    print("Saved Task 2 semantic similarity plot.")

    # --- Plot 5: Fluency Comparison (Perplexity) ---
    original_ppl = [
        m.get("perplexity", {}).get("original_avg", 0) for m in all_metrics.values()
    ]
    rewritten_ppl = [
        m.get("perplexity", {}).get("rewritten_avg", 0) for m in all_metrics.values()
    ]

    fig5, ax5 = plt.subplots(figsize=(10, 6))
    bars7 = ax5.bar(
        x - width / 2, original_ppl, width, label="Original", color=COLORS["secondary"]
    )
    bars8 = ax5.bar(
        x + width / 2, rewritten_ppl, width, label="Rewritten", color=COLORS["primary"]
    )

    ax5.set_ylabel("Avg. Perplexity Score (Lower is Better)")
    ax5.set_title(
        "Fluency Comparison on Rewritten Sentences", fontweight="bold", fontsize=14
    )
    ax5.set_xticks(x)
    ax5.set_xticklabels(model_names, rotation=10, ha="right")
    ax5.legend()
    ax5.grid(axis="y", linestyle="--", alpha=0.6)
    ax5.set_ylim(0, max(original_ppl) * 1.15)
    label_bars(
        ax5, bars7, [f"{v:.0f}" for v in original_ppl]
    )  # Use integer format for large PPL values
    label_bars(ax5, bars8, [f"{v:.0f}" for v in rewritten_ppl])

    fig5.tight_layout()
    plt.savefig(PLOTS_DIR / "task_2_perplexity_comparison.png", dpi=300)
    plt.close(fig5)
    print("Saved Task 2 perplexity comparison plot.")
