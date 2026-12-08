import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def plot_probe_accuracy_by_layer(scores_by_model, path, ylabel="probe accuracy", baseline=None):
    """scores_by_model: {model name: list of one score per layer}. baseline: optional {name: list}
    drawn dashed (for example the random-init or control-task scores)."""
    fig, ax = plt.subplots(figsize=(6, 4))
    for name, scores in scores_by_model.items():
        ax.plot(range(len(scores)), scores, marker="o", label=name)
    for name, scores in (baseline or {}).items():
        ax.plot(range(len(scores)), scores, linestyle="--", label=name)
    ax.set_xlabel("layer")
    ax.set_ylabel(ylabel)
    ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_probe_accuracy_by_model_size(sizes, scores, path, ylabel="probe accuracy (best layer)", labels=None):
    """sizes: parameter counts, scores: one score per size, labels: optional point labels."""
    fig, ax = plt.subplots(figsize=(5, 4))
    ax.plot(sizes, scores, marker="o")
    for x, y, text in zip(sizes, scores, labels or []):
        ax.annotate(text, (x, y), textcoords="offset points", xytext=(4, 4))
    ax.set_xscale("log")
    ax.set_xlabel("parameters")
    ax.set_ylabel(ylabel)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
