import argparse
import csv
from pathlib import Path

import numpy as np
import torch
from sklearn.linear_model import RidgeCV
from sklearn.preprocessing import StandardScaler

from .activations import load
from .config import load_config, pick_device
from .data import load_split
from .model import build_model
from .probes import ALPHAS
from .tokenizer import Tokenizer

TOK = Tokenizer()
PLUS, CROSS = TOK.stoi["+"], TOK.stoi["x"]
SHIFT = 20
N_RANDOM = 5
RANDOM_SEED = 0


# ------------------------------------------------------------
# 1. Steering direction from the sender-balance probe
# ------------------------------------------------------------

def balance_direction(acts, layer):
    # in raw activation space: adding SHIFT * w / |w|² raises the probe's reading by exactly SHIFT
    X, fit = acts["h_pre_marker"][layer].astype(np.float32), acts["fit"]
    scaler = StandardScaler().fit(X[fit])
    probe = RidgeCV(alphas=ALPHAS).fit(scaler.transform(X[fit]), acts["balance_before"][fit])
    w = probe.coef_ / scaler.scale_
    return w / (w @ w), probe, scaler


def random_directions(like, n=N_RANDOM, seed=RANDOM_SEED):
    rng = np.random.default_rng(seed)
    d = rng.normal(size=(n, len(like)))
    return d / np.linalg.norm(d, axis=1, keepdims=True) * np.linalg.norm(like)


# ------------------------------------------------------------
# 2. Patched forward pass
# ------------------------------------------------------------

@torch.no_grad()
def shifted_gaps(model, h_layer, layer, positions, deltas):
    # one row per (position, delta): the clean state at `layer` with only that position shifted, run through
    # the remaining blocks. Earlier positions are untouched and attention is causal, so the output at the
    # shifted position is exact; outputs after it are ignored
    x = h_layer.unsqueeze(0).repeat(len(positions), 1, 1)
    rows = torch.arange(len(positions), device=x.device)
    x[rows, positions] += deltas
    for block in model.blocks[layer:]:
        x = block(x)
    logits = model.lm_head(model.ln_f(x[rows, positions]))
    return (logits[:, PLUS] - logits[:, CROSS]).cpu().numpy()


def run(model, tokens, labels, acts, layer, device):
    direction, _, _ = balance_direction(acts, layer)
    randoms = random_directions(direction)
    conditions = [("probe", +SHIFT, direction * SHIFT), ("probe", -SHIFT, -direction * SHIFT)]
    for i, r in enumerate(randoms):
        conditions += [(f"random_{i}", +SHIFT, r * SHIFT), (f"random_{i}", -SHIFT, -r * SHIFT)]
    deltas = torch.as_tensor(np.stack([np.zeros_like(direction)] + [d for _, _, d in conditions]),
                             dtype=torch.float32, device=device)

    held = ~acts["fit"]
    out = dict(seq=[], k=[], gaps=[])
    for s in np.unique(acts["seq"][held]):
        rows = np.flatnonzero(acts["seq"] == s)
        marker = labels["marker_idx"][s, acts["k"][rows]].astype(np.int64)
        end = int(marker.max())
        idx = torch.as_tensor(tokens[s:s + 1, :end], dtype=torch.long, device=device)
        _, _, hidden = model(idx, return_hidden=True)
        pos = torch.as_tensor(marker - 1, device=device).repeat(len(deltas))
        d = deltas.repeat_interleave(len(rows), dim=0)
        gaps = shifted_gaps(model, hidden[layer][0], layer, pos, d).reshape(len(deltas), len(rows))
        out["seq"].append(np.full(len(rows), s)); out["k"].append(acts["k"][rows]); out["gaps"].append(gaps)
    gaps = np.concatenate(out["gaps"], axis=1)
    return dict(seq=np.concatenate(out["seq"]), k=np.concatenate(out["k"]), clean=gaps[0],
                conditions=[(name, shift) for name, shift, _ in conditions], shifted=gaps[1:])


# ------------------------------------------------------------
# 3. Flip counts per group (SPEC.md H6)
# ------------------------------------------------------------

def groups(amount, balance, valid):
    return {
        "invalid, amount <= balance + 20": ~valid & (amount <= balance + SHIFT),
        "invalid, amount > balance + 20": ~valid & (amount > balance + SHIFT),
        "valid, amount > balance - 20": valid & (amount > balance - SHIFT),
        "valid, amount <= balance - 20": valid & (amount <= balance - SHIFT),
    }


def flip_table(result, acts):
    row_of = {(s, k): i for i, (s, k) in enumerate(zip(acts["seq"], acts["k"]))}
    idx = np.array([row_of[s, k] for s, k in zip(result["seq"], result["k"])])
    amount, balance, valid = acts["amount"][idx], acts["balance_before"][idx], acts["valid"][idx]
    clean_plus = result["clean"] > 0
    correct = clean_plus == valid  # flips are counted only where the clean model was right
    table = []
    for (name, shift), gap in zip(result["conditions"], result["shifted"]):
        for group, mask in groups(amount, balance, valid).items():
            m = mask & correct
            flipped = (gap[m] > 0) != clean_plus[m]
            table.append(dict(direction=name, shift=shift, group=group, n=int(m.sum()),
                              flipped=int(flipped.sum()), frac=float(flipped.mean()) if m.any() else float("nan")))
    return table


def summarise(table):
    # random directions pooled: the mean flip fraction over the N_RANDOM draws
    rows = {}
    for r in table:
        kind = "probe" if r["direction"] == "probe" else "random"
        rows.setdefault((kind, r["shift"], r["group"]), []).append(r)
    return [dict(direction=kind, shift=shift, group=group, n=rs[0]["n"], frac=float(np.mean([r["frac"] for r in rs])))
            for (kind, shift, group), rs in rows.items()]


# ------------------------------------------------------------
# 4. Command line
# ------------------------------------------------------------

def load_model(cfg, ckpt, device):
    model = build_model(cfg["model"], TOK.vocab_size).to(device)
    model.load_state_dict(torch.load(ckpt, map_location=device, weights_only=True)["model"])
    return model.eval()


def main():
    p = argparse.ArgumentParser(description="Steer along the sender-balance probe direction and count marker flips")
    p.add_argument("--config", required=True)
    p.add_argument("--ckpt", required=True)
    p.add_argument("--acts", required=True)
    p.add_argument("--layer", type=int, required=True)
    p.add_argument("--name", required=True)
    p.add_argument("--out", required=True)
    args = p.parse_args()

    cfg = load_config(args.config)
    device = pick_device(cfg["train"].get("device", "auto"))
    tokens, labels = load_split(cfg["data"]["out_dir"], "test", cfg["data"]["seq_len"])
    acts = load(args.acts)
    model = load_model(cfg, args.ckpt, device)

    result = run(model, tokens, labels, acts, args.layer, device)
    table = flip_table(result, acts)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    with open(out / f"{args.name}_flips.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(table[0]))
        w.writeheader()
        w.writerows(table)

    print(f"== {args.name}, layer {args.layer}: flips among transfers the clean model got right")
    print(f"{'direction':>9} {'shift':>6}  {'group':<34} {'n':>6} {'flipped':>8}")
    for r in summarise(table):
        print(f"{r['direction']:>9} {r['shift']:>+6}  {r['group']:<34} {r['n']:>6} {r['frac']:>8.3f}")


if __name__ == "__main__":
    main()
