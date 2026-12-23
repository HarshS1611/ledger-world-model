import argparse
import csv
from contextlib import contextmanager
from pathlib import Path

import numpy as np
from sklearn.linear_model import RidgeCV
from sklearn.metrics import r2_score
from sklearn.preprocessing import StandardScaler

from .activations import collect, load
from .config import load_config, pick_device
from .data import load_split
from .intervene import load_model
from .probes import ALPHAS


# ------------------------------------------------------------
# 1. Masking attention heads
# ------------------------------------------------------------

def parse_head(name):
    block, head = name[1:].split("H")
    return int(block), int(head)


@contextmanager
def mask_heads(model, heads):
    # same as Chaewon's pruning_pilot.gates with a 0 gate: the head's output is zeroed at every position
    # before the heads are concatenated
    hooks = [model.blocks[b].sa.heads[h].register_forward_hook(lambda m, i, out: out * 0) for b, h in heads]
    try:
        yield
    finally:
        for hook in hooks:
            hook.remove()


def pre_marker_states(model, tokens, labels, acts, heads, device):
    positions = labels["marker_idx"][acts["seq"], acts["k"]].astype(np.int64) - 1
    with mask_heads(model, heads):
        return collect(model, tokens, acts["seq"], positions, device=device)


# ------------------------------------------------------------
# 2. Old probe (fitted on the unmasked model) and refitted probe
# ------------------------------------------------------------

def _ridge(X, y, fit):
    X = X.astype(np.float32)
    scaler = StandardScaler().fit(X[fit])
    return scaler, RidgeCV(alphas=ALPHAS).fit(scaler.transform(X[fit]), y[fit])


def old_and_refit(X_normal, X_masked, y, fit):
    scaler, old = _ridge(X_normal, y, fit)
    old_r2 = r2_score(y[~fit], old.predict(scaler.transform(X_masked[~fit].astype(np.float32))))
    scaler_m, new = _ridge(X_masked, y, fit)
    refit_r2 = r2_score(y[~fit], new.predict(scaler_m.transform(X_masked[~fit].astype(np.float32))))
    return float(old_r2), float(refit_r2)


# ------------------------------------------------------------
# 3. Command line
# ------------------------------------------------------------

def main():
    p = argparse.ArgumentParser(description="Sender-balance probes on a model with attention heads masked")
    p.add_argument("--config", required=True)
    p.add_argument("--ckpt", required=True)
    p.add_argument("--acts", required=True, help="unmasked acts_trained.npz of the same checkpoint")
    p.add_argument("--heads", nargs="+", required=True, help="e.g. L2H0 L2H3, each masked on its own")
    p.add_argument("--name", required=True)
    p.add_argument("--out", required=True)
    args = p.parse_args()

    cfg = load_config(args.config)
    d = cfg["data"]
    device = pick_device(cfg["train"].get("device", "auto"))
    tokens, labels = load_split(d["out_dir"], "test", d["seq_len"])
    model = load_model(cfg, args.ckpt, device)
    acts = load(args.acts)
    normal, y, fit = acts["h_pre_marker"], acts["balance_before"].astype(np.float64), acts["fit"]

    # sanity check: masking nothing must give back the saved activations exactly
    unmasked = pre_marker_states(model, tokens, labels, acts, [], device)
    assert np.array_equal(unmasked, normal), "unmasked states differ from the saved activations"

    rows = []
    for name in args.heads:
        block, head = parse_head(name)
        masked = pre_marker_states(model, tokens, labels, acts, [(block, head)], device)
        for layer in range(len(normal)):
            normal_r2, _ = old_and_refit(normal[layer], normal[layer], y, fit)
            old_r2, refit_r2 = old_and_refit(normal[layer], masked[layer], y, fit)
            rows.append(dict(model=args.name, head=name, layer=layer, after_mask=layer > block,
                             normal_r2=normal_r2, old_r2=old_r2, refit_r2=refit_r2))
            print(f"{args.name} {name} layer {layer}: normal {normal_r2:.3f}  old {old_r2:.3f}  refit {refit_r2:.3f}",
                  flush=True)

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    with open(out / f"{args.name}_masking.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


if __name__ == "__main__":
    main()
