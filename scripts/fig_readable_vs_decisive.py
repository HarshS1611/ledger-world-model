from pathlib import Path

import csv

import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "posts" / "fig_readable_vs_decisive.png"

PROBE_SRC = {
    ("1M", 0): ("results/probes/probes.csv", "1M"),
    ("1M", 1): ("results/seeds/probes_s1m_seed1/probes.csv", "1M-seed1"),
    ("1M", 2): ("results/seeds/probes_s1m_seed2/probes.csv", "1M-seed2"),
    ("3M", 0): ("results/probes/probes.csv", "3M"),
    ("3M", 1): ("results/seeds/probes_s3m_seed1/probes.csv", "3M-seed1"),
    ("3M", 2): ("results/seeds/probes_s3m_seed2/probes.csv", "3M-seed2"),
}
PATCH_SRC = {
    ("1M", 0): "results/patching/1M_patching.csv",
    ("1M", 1): "results/seeds/patching/1M-seed1_patching.csv",
    ("1M", 2): "results/seeds/patching/1M-seed2_patching.csv",
    ("3M", 0): "results/patching/3M_patching.csv",
    ("3M", 1): "results/seeds/patching/3M-seed1_patching.csv",
    ("3M", 2): "results/seeds/patching/3M-seed2_patching.csv",
}
N_LAYERS = {"1M": 6, "3M": 8}
SEEDS = [0, 1, 2]

INK, INK2, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
BLUE, ORANGE = "#257de0", "#f47230"


def read_rows(path):
    with open(ROOT / path, newline="") as f:
        return list(csv.DictReader(f))


def load_probe(model, seed):
    path, name = PROBE_SRC[(model, seed)]
    rows = [r for r in read_rows(path) if r["model"] == name and r["trained"] == "True"
            and r["probe"] == "sender_balance" and r["metric"] == "r2"]
    rows.sort(key=lambda r: int(r["layer"]))
    layers = [int(r["layer"]) for r in rows]
    assert layers == list(range(N_LAYERS[model])), (model, seed, layers)
    return np.array([float(r["value"]) for r in rows])


def load_patch(model, seed):
    rows = sorted(read_rows(PATCH_SRC[(model, seed)]), key=lambda r: int(r["layer"]))
    layers = [int(r["layer"]) for r in rows]
    assert layers == list(range(N_LAYERS[model])), (model, seed, layers)
    return np.array([float(r["transfer_rate"]) for r in rows])


def main():
    data = {}
    for model in N_LAYERS:
        data[model] = {
            "probe": np.stack([load_probe(model, s) for s in SEEDS]),
            "patch": np.stack([load_patch(model, s) for s in SEEDS]),
        }

    plt.rcParams.update({"font.size": 10, "axes.edgecolor": AXIS, "xtick.color": INK2,
                         "ytick.color": INK2, "axes.labelcolor": INK2})
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.6), sharey=True)
    series = [
        ("probe", "linearly readable (probe R²)", BLUE, "o", -0.17),
        ("patch", "decisive (patching transfer)", ORANGE, "s", 0.17),
    ]
    titles = {"1M": "1M (5 blocks)", "3M": "3M (7 blocks)"}

    for ax, model in zip(axes, N_LAYERS):
        x = np.arange(N_LAYERS[model])
        for key, label, color, marker, dx in series:
            vals = data[model][key]
            mean, lo, hi = vals.mean(0), vals.min(0), vals.max(0)
            # seed dots sit just beside each bar so the mean marker does not hide them
            for row in vals:
                ax.scatter(x + dx, row, s=10, color=color, alpha=0.45, linewidths=0, zorder=2)
            ax.errorbar(x, mean, yerr=[mean - lo, hi - mean], color=color, lw=2, marker=marker,
                        ms=6, capsize=3, elinewidth=1.2, label=label, zorder=3)
            if key == "patch":
                # layer 0 and the last layer are 0 and 1 by construction, so draw them hollow
                ends = [0, x[-1]]
                ax.scatter(ends, mean[ends], s=40, marker=marker, facecolor="white",
                           edgecolor=color, linewidths=1.4, zorder=4)
        ax.set_title(titles[model], color=INK, fontsize=11, loc="left")
        ax.set_xticks(x)
        ax.set_xlabel("layer (hidden-state index)")
        ax.set_ylim(-0.03, 1.03)
        ax.set_xlim(-0.45, x[-1] + 0.45)
        ax.grid(axis="y", color=GRID, lw=0.8)
        ax.set_axisbelow(True)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
    axes[0].set_ylabel("score (0 to 1)")

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 0.945), ncol=2,
               frameon=False, fontsize=10, labelcolor=INK)
    fig.suptitle("Readable is not decisive", x=0.5, y=0.995, fontsize=14, color=INK, fontweight="bold")
    fig.text(0.5, 0.015,
             "Lines: mean over 3 seeds; bars: range (min to max) over 3 seeds; faint dots beside each bar: individual seeds.\n"
             "Probe R² for the sender's balance at the position before the marker. Patching swaps that one "
             "position's hidden state\nwith the one from a counterfactual ledger; transfer = share of pairs "
             "where the +/x prediction flips to the counterfactual one.\n"
             "Hollow squares: patching at layer 0 and the last layer gives 0 and 1 by construction (sanity checks, not findings).",
             ha="center", va="bottom", fontsize=8.5, color=INK2)
    fig.subplots_adjust(left=0.07, right=0.98, bottom=0.28, top=0.80, wspace=0.08)
    OUT.parent.mkdir(exist_ok=True)
    fig.savefig(OUT, dpi=200, facecolor="white")

    for model in N_LAYERS:
        for key in ("probe", "patch"):
            vals = data[model][key]
            for s in SEEDS:
                print(model, key, f"seed{s}", " ".join(f"{v:.3f}" for v in vals[s]))
            print(model, key, "mean ", " ".join(f"{v:.3f}" for v in vals.mean(0)))
            print(model, key, "min  ", " ".join(f"{v:.3f}" for v in vals.min(0)))
            print(model, key, "max  ", " ".join(f"{v:.3f}" for v in vals.max(0)))


if __name__ == "__main__":
    main()
