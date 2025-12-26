import json
import matplotlib.pyplot as plt
from src.config import RESULTS_DIR, RESULTS_DIR_TASK_1, PLOTS_DIR
from pypalettes import load_cmap
import numpy as np
from collections import defaultdict


cmap = load_cmap("pink_material")


def visualize():

    # Plots for task 1
    plot_hyperparameter_search_results()
    plot_thresholds()
    plot_test_results()
    plot_test_cm()


def plot_hyperparameter_search_results():

    models = ["BERT", "ToxicBERT", "HateBERT"]

    id_to_model = {
        **{i: "BERT" for i in range(0, 4)},
        **{i: "ToxicBERT" for i in range(4, 8)},
        **{i: "HateBERT" for i in range(8, 12)},
    }

    # model -> (ul, lr) -> scores
    scores_ul_lr = defaultdict(lambda: defaultdict(list))

    # model -> aggregation -> scores
    scores_agg = defaultdict(lambda: defaultdict(list))

    # Load data
    for exp_id in range(12):
        model = id_to_model[exp_id]
        metrics_path = RESULTS_DIR_TASK_1 / f"exp_{exp_id}" / "val" / "metrics.json"

        with open(metrics_path) as f:
            metrics = json.load(f)

        for entry in metrics["all_results"]:
            p = entry["params"]
            s = entry["val_score"]

            scores_ul_lr[model][(p["unfreeze_layers"], p["lr"])].append(s)
            scores_agg[model][p["aggregation"]].append(s)

    # Plot A: UL / LR (grouped)
    combos = sorted(next(iter(scores_ul_lr.values())).keys())
    x = np.arange(len(combos))
    width = 0.25

    colors = cmap(np.linspace(0.35, 0.85, len(models)))

    plt.figure(figsize=(11.5, 4.5))

    for i, model in enumerate(models):
        means = [np.mean(scores_ul_lr[model][combo]) for combo in combos]
        plt.bar(x + i * width, means, width, label=model, color=colors[i])

    labels = [f"UL={ul}, LR={lr:.0e}" for ul, lr in combos]
    plt.xticks(x + width, labels, rotation=45, ha="right")
    plt.ylabel("Validation Score")
    plt.legend()
    plt.tight_layout()

    plt.savefig(PLOTS_DIR / "grouped_ul_lr.png", dpi=300)
    plt.close()

    # Plot B: Aggregation (grouped)
    aggs = sorted(next(iter(scores_agg.values())).keys())
    x = np.arange(len(aggs))

    plt.figure(figsize=(6, 4))

    for i, model in enumerate(models):
        means = [np.mean(scores_agg[model][agg]) for agg in aggs]
        plt.bar(x + i * width, means, width, label=model, color=colors[i])

    plt.xticks(x + width, aggs)
    plt.ylabel("Validation Score")
    plt.legend()
    plt.tight_layout()

    plt.savefig(PLOTS_DIR / "grouped_aggregation.png", dpi=300)
    plt.close()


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

            thresholds = []
            f1s = []

            with open(threshold_file) as f:
                for line in f:
                    left, right = line.strip().split("|")
                    thresholds.append(float(left.split("=")[1]))
                    f1s.append(float(right.split("=")[1]))

            thresholds = np.array(thresholds)
            f1s = np.array(f1s)

            # Plot full line
            ax.plot(
                thresholds,
                f1s,
                color=model_colors[model],
                linestyle=linestyles[ng],
                linewidth=2,
                alpha=0.9,
            )

            # Add marker only at best threshold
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

    fig.savefig(PLOTS_DIR / "thresholds_subplots.png", dpi=300)
    plt.close(fig)


def plot_test_results():

    model_groups = {
        "BERT": [0, 1, 2, 3],
        "ToxicBERT": [4, 5, 6, 7],
        "HateBERT": [8, 9, 10, 11],
    }

    metrics_to_plot = ["precision", "recall", "f1", "accuracy"]

    best_results = {}

    # -------- Select best experiment per model (by F1)
    for model, ids in model_groups.items():
        best_f1 = -1
        best_metrics = None

        for exp_id in ids:
            metrics_path = RESULTS_DIR / "task_1" / f"exp_{exp_id}" / "metrics.json"
            with open(metrics_path) as f:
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
        ax.bar(x + i * width, values, width, label=model, color=color)

    ax.set_xticks(x + width)
    ax.set_xticklabels(metrics_to_plot)
    ax.set_ylabel("Score")
    ax.set_ylim(0, 1)
    ax.legend()

    fig.tight_layout()
    fig.savefig(PLOTS_DIR / "test_results_metrics.png", dpi=300)
    plt.close(fig)


def plot_test_cm():
    PLOTS_DIR.mkdir(parents=True, exist_ok=True)

    cmap = load_cmap("pink_material")

    model_groups = {
        "BERT": [0, 1, 2, 3],
        "ToxicBERT": [4, 5, 6, 7],
        "HateBERT": [8, 9, 10, 11],
    }

    best_results = {}

    for model, ids in model_groups.items():
        best_f1 = -1
        best_metrics = None

        for exp_id in ids:
            metrics_path = RESULTS_DIR / "task_1" / f"exp_{exp_id}" / "metrics.json"
            with open(metrics_path) as f:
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

    fig.subplots_adjust(
        top=0.85,
        bottom=0.15,
        wspace=0.25,
    )

    fig.savefig(PLOTS_DIR / "test_confusion_matrices.png", dpi=300)
    plt.close(fig)
