import json
from collections import defaultdict

import matplotlib.pyplot as plt
import numpy as np
from pypalettes import load_cmap

from src.config import RESULTS_DIR, RESULTS_DIR_TASK_1, PLOTS_DIR


# =====================================================
# Global settings
# =====================================================

cmap = load_cmap("pink_material")


def visualize():
    plot_hyperparameter_search_results()
    plot_hyperparameter_search_results(add_labels=True)
    plot_thresholds()
    plot_test_results()
    plot_test_results(add_labels=True)
    plot_test_cm()
    plot_annotator_agreement()
    plot_model_vs_annotators()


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

    # =====================================================
    # Plot A: Unfreeze layers / learning rate (grouped)
    # =====================================================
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

    # =====================================================
    # Plot B: Aggregation method (grouped)
    # =====================================================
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
