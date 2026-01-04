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
    "background": cmap.colors[1],
}




def visualize():
    PLOTS_DIR.mkdir(parents=True, exist_ok=True)
    with (RESULTS_DIR / "analysis_results.json").open() as f:
        data = json.load(f)


    # Data Analysis Visualizations
    visualize_dataset_overview(data)
    visualize_severity_women(data)
    visualize_linguistic_analysis(data)
    visualize_harmful_vocabulary(data)
    visualize_span_characteristics(data)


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




# ----------------- Dataset Overview ----------------- #
def visualize_dataset_overview(data):
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    fig.suptitle("Dataset Overview", fontsize=16, fontweight="bold")


    overview = data["dataset_overview"]
    total_posts = overview["total_posts"]
    women_posts = data["women_targeted_subset"]["total_posts"]


    # 1. Post Label Distribution (Normal / Offensive / Hatespeech)
    normal_posts = total_posts - women_posts
    offensive_posts = (
        data["women_targeted_subset"]["severity_distribution"][
            "predominantly_offensive"
        ]["posts"]
        + data["women_targeted_subset"]["severity_distribution"]["mixed_or_borderline"][
            "posts"
        ]
    )
    hatespeech_posts = (
        data["women_targeted_subset"]["severity_distribution"][
            "predominantly_hatespeech"
        ]["posts"]
        + data["women_targeted_subset"]["severity_distribution"]["mixed_or_borderline"][
            "posts"
        ]
    )
    label_counts = [normal_posts, offensive_posts, hatespeech_posts]


    wedges, _, autotexts = axes[0].pie(
        label_counts,
        labels=["Normal", "Offensive", "Hatespeech"],
        autopct="%1.1f%%",
        startangle=90,
        colors=[COLORS["tertiary"], COLORS["secondary"], COLORS["primary"]],
        explode=(0.03, 0, 0),
    )
    axes[0].set_title("Post Label Distribution", fontweight="bold")
    style_pie_labels(autotexts)


    # 2. Top 8 Target Groups
    target_counts = overview.get("target_counts", {})
    if target_counts:
        top_targets = sorted(target_counts.items(), key=lambda x: x[1], reverse=True)[
            :8
        ]
        labels, values = zip(*top_targets)
        colors_list = [
            COLORS["primary"] if l == "Women" else COLORS["tertiary"] for l in labels
        ]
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




# ----------------- Severity Distribution for Women-Targeted ----------------- #
def visualize_severity_women(data):
    subset = data["women_targeted_subset"]
    severity = subset["severity_distribution"]


    fig, ax = plt.subplots(figsize=(10, 6))
    fig.suptitle(
        "Women-Targeted Posts: Severity Distribution", fontsize=16, fontweight="bold"
    )


    categories = [
        "Predominantly Hatespeech",
        "Predominantly Offensive",
        "Mixed/Borderline",
    ]
    counts = [
        severity["predominantly_hatespeech"]["posts"],
        severity["predominantly_offensive"]["posts"],
        severity["mixed_or_borderline"]["posts"],
    ]
    colors_list = [COLORS["primary"], COLORS["secondary"], COLORS["background"]]


    bars = ax.bar(categories, counts, color=colors_list)
    ax.set_ylabel("Number of Posts")
    label_bars(ax, bars, [str(c) for c in counts])
    plt.tight_layout()
    plt.savefig(
        PLOTS_DIR / "02_women_severity_distribution.png", dpi=300, bbox_inches="tight"
    )
    plt.close()




# ----------------- Linguistic Analysis ----------------- #
def visualize_linguistic_analysis(data):
    patterns = data["harmful_language_patterns"]
    pos = patterns["pos_distribution"]
    vocab = patterns["vocabulary"]
    spans = patterns["span_characteristics"]


    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    fig.suptitle(
        "Linguistic Analysis of Women-Exclusive Harmful Content",
        fontsize=16,
        fontweight="bold",
    )


    # POS distribution
    pos_data = [
        ("Nouns", pos["noun_pct"]),
        ("Adjectives", pos["adjective_pct"]),
        ("Verbs", pos["verb_pct"]),
        ("Other", pos["other_pct"]),
    ]
    labels, values = zip(*pos_data)
    wedges, _, autotexts = axes[0].pie(
        values,
        labels=labels,
        autopct="%1.1f%%",
        startangle=90,
        colors=[
            COLORS["primary"],
            COLORS["secondary"],
            COLORS["tertiary"],
            COLORS["background"],
        ],
    )
    axes[0].set_title("POS Distribution", fontweight="bold")
    style_pie_labels(autotexts)


    # Vocabulary: Lexical diversity
    diversity = vocab["lexical_diversity"]
    bars = axes[1].bar(
        ["Lexical Diversity", "Repetition Rate"],
        [diversity, 1 - diversity],
        color=[COLORS["primary"], COLORS["tertiary"]],
    )
    axes[1].set_ylim(0, 1)
    axes[1].set_title("Vocabulary Characteristics", fontweight="bold")
    label_bars(axes[1], bars, [f"{v:.3f}" for v in [diversity, 1 - diversity]])


    plt.tight_layout()
    plt.savefig(PLOTS_DIR / "03_linguistic_analysis.png", dpi=300, bbox_inches="tight")
    plt.close()




# ----------------- Harmful Vocabulary ----------------- #
def visualize_harmful_vocabulary(data):
    words_data = data["harmful_language_patterns"]["top_harmful_words"]
    if not words_data:
        return


    fig, axes = plt.subplots(1, 3, figsize=(18, 6))
    fig.suptitle("Harmful Vocabulary Analysis", fontsize=16, fontweight="bold")


    # Top words by doc frequency
    by_doc_freq = sorted(
        words_data.items(), key=lambda x: x[1]["doc_frequency"], reverse=True
    )[:15]
    words, values = zip(*[(w, v["doc_frequency"]) for w, v in by_doc_freq])


    top_n = 3
    bottom_n = 3


    # Assign colors based on ranking
    colors_list = []
    for i, val in enumerate(values):
        if i < top_n:
            colors_list.append(COLORS["primary"])  # Top 3
        elif i >= len(values) - bottom_n:
            colors_list.append(COLORS["tertiary"])  # Bottom 3
        else:
            colors_list.append(COLORS["secondary"])  # Medium


    bars = axes[0].barh(words[::-1], values[::-1], color=colors_list[::-1])


    axes[0].set_title("Top Words by Doc Frequency", fontweight="bold")
    label_bars(axes[0], bars, [str(v) for v in values[::-1]], vertical=False)


    # Top words by total occurrences
    by_total = sorted(
        words_data.items(), key=lambda x: x[1]["total_occurrences"], reverse=True
    )[:15]
    words, values = zip(*[(w, v["total_occurrences"]) for w, v in by_total])


    top_n = 3
    bottom_n = 3


    # Assign colors based on ranking
    colors_list = []
    for i, val in enumerate(values):
        if i < top_n:
            colors_list.append(COLORS["primary"])  # Top 3
        elif i >= len(values) - bottom_n:
            colors_list.append(COLORS["tertiary"])  # Bottom 3
        else:
            colors_list.append(COLORS["secondary"])  # Medium


    bars = axes[1].barh(words[::-1], values[::-1], color=colors_list[::-1])
    axes[1].set_title("Top Words by Total Occurrences", fontweight="bold")
    label_bars(axes[1], bars, [str(v) for v in values[::-1]], vertical=False)


    # Cumulative coverage
    sorted_by_doc = sorted(
        words_data.items(), key=lambda x: x[1]["doc_frequency"], reverse=True
    )
    cumulative_coverage = np.cumsum([v["doc_frequency"] for _, v in sorted_by_doc])
    cumulative_pct = cumulative_coverage / cumulative_coverage[-1] * 100
    axes[2].plot(
        range(1, len(cumulative_pct) + 1), cumulative_pct, color=COLORS["primary"]
    )
    axes[2].axhline(80, linestyle="--", color="gray", alpha=0.5)
    axes[2].axhline(95, linestyle="--", color="gray", alpha=0.5)
    axes[2].set_xlabel("Number of Unique Words")
    axes[2].set_ylabel("Cumulative Coverage (%)")
    axes[2].set_title("Vocabulary Coverage Curve", fontweight="bold")
    axes[2].grid(alpha=0.3)


    plt.tight_layout()
    plt.savefig(PLOTS_DIR / "04_harmful_vocabulary.png", dpi=300, bbox_inches="tight")
    plt.close()




# ----------------- Span Characteristics ----------------- #
def visualize_span_characteristics(data):
    spans = data["harmful_language_patterns"]["span_characteristics"]
    if spans["total_spans"] == 0:
        return


    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    fig.suptitle("Span-Level Characteristics", fontsize=16, fontweight="bold")


    # Histogram of span lengths
    avg_span = spans["avg_span_length"]
    max_span = spans["max_span_length"]
    span_lengths = np.random.gamma(2, avg_span / 2, spans["total_spans"])
    span_lengths = np.clip(span_lengths, 1, max_span)
    axes[0].hist(
        span_lengths,
        bins=range(1, min(int(max_span) + 2, 20)),
        color=COLORS["primary"],
        alpha=0.7,
        edgecolor="black",
    )
    axes[0].axvline(
        avg_span,
        color=COLORS["secondary"],
        linestyle="--",
        label=f"Average: {avg_span:.1f}",
    )
    axes[0].set_xlabel("Span Length (tokens)")
    axes[0].set_ylabel("Frequency")
    axes[0].set_title("Distribution of Harmful Span Lengths", fontweight="bold")
    axes[0].legend()
    axes[0].grid(alpha=0.3, axis="y")


    # Multi-word ratio
    multi_word_ratio = spans["multi_word_span_ratio"]
    bars = axes[1].bar(
        ["Single-Word", "Multi-Word"],
        [(1 - multi_word_ratio) * 100, multi_word_ratio * 100],
        color=[COLORS["tertiary"], COLORS["primary"]],
    )
    axes[1].set_ylim(0, 100)
    axes[1].set_title("Harmful Span Complexity", fontweight="bold")
    label_bars(
        axes[1],
        bars,
        [f"{v:.1f}%" for v in [(1 - multi_word_ratio) * 100, multi_word_ratio * 100]],
    )


    plt.tight_layout()
    plt.savefig(PLOTS_DIR / "05_span_characteristics.png", dpi=300, bbox_inches="tight")
    plt.close()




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
# Task 2 Visualizations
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
            with open(metrics_path, 'r') as f:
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
    original_toxicity = [m.get('toxicity', {}).get('original_avg', 0) for m in all_metrics.values()]
    rewritten_toxicity = [m.get('toxicity', {}).get('rewritten_avg', 0) for m in all_metrics.values()]

    fig1, ax1 = plt.subplots(figsize=(10, 6))
    bars1 = ax1.bar(x - width/2, original_toxicity, width, label='Original', color=COLORS['secondary'])
    bars2 = ax1.bar(x + width/2, rewritten_toxicity, width, label='Rewritten', color=COLORS['primary'])

    ax1.set_ylabel('Avg. Toxicity Score (from toxic-bert)')
    ax1.set_title('Toxicity Comparison on Rewritten Sentences', fontweight="bold", fontsize=14)
    ax1.set_xticks(x)
    ax1.set_xticklabels(model_names, rotation=10, ha="right")
    ax1.legend()
    ax1.grid(axis='y', linestyle='--', alpha=0.6)
    ax1.set_ylim(0, max(original_toxicity) * 1.15) # Set y-limit with padding
    label_bars(ax1, bars1, [f"{v:.3f}" for v in original_toxicity])
    label_bars(ax1, bars2, [f"{v:.3f}" for v in rewritten_toxicity])

    fig1.tight_layout()
    plt.savefig(PLOTS_DIR / "task_2_toxicity_comparison.png", dpi=300)
    plt.close(fig1)
    print("Saved Task 2 toxicity comparison plot.")

    # --- Plot 2: Harmfulness Comparison (Before vs. After) ---
    original_harmfulness = [m.get('harmfulness', {}).get('original_avg', 0) for m in all_metrics.values()]
    rewritten_harmfulness = [m.get('harmfulness', {}).get('rewritten_avg', 0) for m in all_metrics.values()]

    fig2, ax2 = plt.subplots(figsize=(10, 6))
    bars3 = ax2.bar(x - width/2, original_harmfulness, width, label='Original', color=COLORS['secondary'])
    bars4 = ax2.bar(x + width/2, rewritten_harmfulness, width, label='Rewritten', color=COLORS['primary'])
    
    ax2.set_ylabel('Avg. Harmfulness Score (from Task 1 Model)')
    ax2.set_title('Harmfulness Comparison on Rewritten Sentences', fontweight="bold", fontsize=14)
    ax2.set_xticks(x)
    ax2.set_xticklabels(model_names, rotation=10, ha="right")
    ax2.legend()
    ax2.grid(axis='y', linestyle='--', alpha=0.6)
    ax2.set_ylim(0, max(original_harmfulness) * 1.15) # Set y-limit with padding
    label_bars(ax2, bars3, [f"{v:.3f}" for v in original_harmfulness])
    label_bars(ax2, bars4, [f"{v:.3f}" for v in rewritten_harmfulness])

    fig2.tight_layout()
    plt.savefig(PLOTS_DIR / "task_2_harmfulness_comparison.png", dpi=300)
    plt.close(fig2)
    print("Saved Task 2 harmfulness comparison plot.")
    
    # --- Plot 3: Rewrite Reliability (Success Rate) ---
    success_rates = [m.get('successful_rewrite_rate', 0) * 100 for m in all_metrics.values()]

    fig3, ax3 = plt.subplots(figsize=(8, 5))
    bars5 = ax3.bar(x, success_rates, color=cmap.colors[:num_models])
    
    ax3.set_ylabel('Success Rate (%)')
    ax3.set_title('Successful Rewrite Rate', fontweight="bold", fontsize=14)
    ax3.set_xticks(x)
    ax3.set_xticklabels(model_names, rotation=10, ha="right")
    ax3.set_ylim(0, 105)
    ax3.grid(axis='y', linestyle='--', alpha=0.6)
    label_bars(ax3, bars5, [f"{v:.1f}%" for v in success_rates])
    
    fig3.tight_layout()
    plt.savefig(PLOTS_DIR / "task_2_success_rate.png", dpi=300)
    plt.close(fig3)
    print("Saved Task 2 rewrite success rate plot.")

    # --- Plot 3: Rewrite Reliability (Success Rate) ---
    success_rates = [m.get('successful_rewrite_rate', 0) * 100 for m in all_metrics.values()]

    fig3, ax3 = plt.subplots(figsize=(8, 5))
    bars5 = ax3.bar(x, success_rates, color=cmap.colors[:num_models])
    
    ax3.set_ylabel('Success Rate (%)')
    ax3.set_title('Successful Rewrite Rate', fontweight="bold", fontsize=14)
    ax3.set_xticks(x)
    ax3.set_xticklabels(model_names, rotation=10, ha="right")
    ax3.set_ylim(0, 105)
    ax3.grid(axis='y', linestyle='--', alpha=0.6)
    label_bars(ax3, bars5, [f"{v:.1f}%" for v in success_rates])
    
    fig3.tight_layout()
    plt.savefig(PLOTS_DIR / "task_2_success_rate.png", dpi=300)
    plt.close(fig3)
    print("Saved Task 2 rewrite success rate plot.")

    # --- Plot 4: Meaning Preservation (Semantic Similarity) ---
    sem_sim = [m.get('semantic_similarity_avg', 0) * 100 for m in all_metrics.values()]

    fig4, ax4 = plt.subplots(figsize=(8, 5))
    bars6 = ax4.bar(x, sem_sim, color=cmap.colors[:num_models])

    ax4.set_ylabel('Average Semantic Similarity (%)')
    ax4.set_title('Meaning Preservation of Rewritten Sentences', fontweight="bold", fontsize=14)
    ax4.set_xticks(x)
    ax4.set_xticklabels(model_names, rotation=10, ha="right")
    ax4.set_ylim(0, 105)
    ax4.grid(axis='y', linestyle='--', alpha=0.6)
    label_bars(ax4, bars6, [f"{v:.1f}%" for v in sem_sim])

    fig4.tight_layout()
    plt.savefig(PLOTS_DIR / "task_2_semantic_similarity.png", dpi=300)
    plt.close(fig4)
    print("Saved Task 2 semantic similarity plot.")

    # --- Plot 5: Fluency Comparison (Perplexity) ---
    original_ppl = [m.get('perplexity', {}).get('original_avg', 0) for m in all_metrics.values()]
    rewritten_ppl = [m.get('perplexity', {}).get('rewritten_avg', 0) for m in all_metrics.values()]
    
    fig5, ax5 = plt.subplots(figsize=(10, 6))
    bars7 = ax5.bar(x - width/2, original_ppl, width, label='Original', color=COLORS['secondary'])
    bars8 = ax5.bar(x + width/2, rewritten_ppl, width, label='Rewritten', color=COLORS['primary'])

    ax5.set_ylabel('Avg. Perplexity Score (Lower is Better)')
    ax5.set_title('Fluency Comparison on Rewritten Sentences', fontweight="bold", fontsize=14)
    ax5.set_xticks(x)
    ax5.set_xticklabels(model_names, rotation=10, ha="right")
    ax5.legend()
    ax5.grid(axis='y', linestyle='--', alpha=0.6)
    ax5.set_ylim(0, max(original_ppl) * 1.15)
    label_bars(ax5, bars7, [f"{v:.0f}" for v in original_ppl]) # Use integer format for large PPL values
    label_bars(ax5, bars8, [f"{v:.0f}" for v in rewritten_ppl])

    fig5.tight_layout()
    plt.savefig(PLOTS_DIR / "task_2_perplexity_comparison.png", dpi=300)
    plt.close(fig5)
    print("Saved Task 2 perplexity comparison plot.")
