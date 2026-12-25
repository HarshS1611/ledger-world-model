import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from .activations import load
from .config import load_config
from .intervene import load_model
from .masking import _ridge, mask_heads, parse_head
from .tokenizer import Tokenizer

TOK = Tokenizer()
CONFIGS = ["dense"] + [f"L2H{h}" for h in range(6)]
MARGINS = [1, 2, 5, 10, 20]
SCORE_ATOL = 1e-3
DRAWS = 2000


# ------------------------------------------------------------
# 1. Chaewon's margin set
# ------------------------------------------------------------

def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def load_margin_set(examples_path, scores_path):
    examples = json.loads(Path(examples_path).read_text())["examples"]
    scores = json.loads(Path(scores_path).read_text())
    keys = [(e["block_id"], e["balance_margin"]) for e in examples]
    assert [tuple(k) for k in scores["record_keys"]] == keys, "score order differs from the examples"
    assert set(scores["scores"]) == set(CONFIGS)
    for e in examples:
        m = e["marker_index"]
        assert e["text"][m] == e["label"] and e["text"][m + 1] == ";"
        assert TOK.chars[0] not in e["text"][:m + 2] and set(e["text"][m + 2:]) <= {TOK.chars[0]}
        assert e["sender_balance"] - e["amount"] == e["balance_margin"]
    theirs = {k: np.asarray(v, dtype=np.float64) for k, v in scores["scores"].items()}
    return examples, theirs, scores["checkpoint_sha256"]


def history_index(examples):
    # idx[i, j, 0] is history i at margin +MARGINS[j], idx[i, j, 1] at -MARGINS[j]
    pos = {(e["block_id"], e["balance_margin"]): n for n, e in enumerate(examples)}
    blocks = sorted({e["block_id"] for e in examples})
    return np.array([[[pos[b, m], pos[b, -m]] for m in MARGINS] for b in blocks])


# ------------------------------------------------------------
# 2. Scores and hidden states at the position before the marker
# ------------------------------------------------------------

def scores_and_states(model, tokens, positions, heads, batch_size=64, device="cpu"):
    plus, x = TOK.stoi["+"], TOK.stoi["x"]
    scores, states = [], []
    with torch.no_grad(), mask_heads(model, heads):
        for start in range(0, len(tokens), batch_size):
            batch = torch.as_tensor(tokens[start:start + batch_size], dtype=torch.long, device=device)
            t = torch.as_tensor(positions[start:start + batch_size], device=device)
            b = torch.arange(len(batch), device=device)
            logits, _, hidden = model(batch, return_hidden=True)
            z = logits[b, t]
            scores.append((z[:, plus] - z[:, x]).double().cpu().numpy())
            states.append(np.stack([h[b, t].float().cpu().numpy() for h in hidden]))
    return np.concatenate(scores), np.concatenate(states, axis=1)


# ------------------------------------------------------------
# 3. Shifts, correlation and slopes
# ------------------------------------------------------------

def pair_mean(values, idx):
    return values[idx].mean(axis=-1)


def pearson(a, b):
    a, b = a - a.mean(), b - b.mean()
    return float((a * b).sum() / np.sqrt((a * a).sum() * (b * b).sum()))


def bootstrap_r(a, b, draws=DRAWS, seed=0):
    rng = np.random.default_rng(seed)
    rs = [pearson(a[s], b[s]) for s in rng.integers(0, len(a), (draws, len(a)))]
    return [float(q) for q in np.quantile(rs, [0.025, 0.975])]


def slope(x, y):
    x = x - x.mean()
    return float((x * (y - y.mean())).sum() / (x * x).sum())


def verdict(r, r_controls):
    band = "balance" if r >= 0.5 else "decision step" if r < 0.3 else "mixed"
    if band == "balance" and not r > max(r_controls):
        return "not distinguishable from a general perturbation"
    return band


# ------------------------------------------------------------
# 4. Command line
# ------------------------------------------------------------

def main():
    p = argparse.ArgumentParser(description="H9: balance-probe shift vs decision-midpoint shift on Chaewon's margin set")
    p.add_argument("--config", required=True)
    p.add_argument("--ckpt", required=True)
    p.add_argument("--acts", required=True, help="unmasked acts_trained.npz of the same checkpoint")
    p.add_argument("--examples", required=True, help="margin_evaluation.json")
    p.add_argument("--scores", required=True, help="single_head_margin/scores.json")
    p.add_argument("--layers", nargs="+", type=int, default=[7, 3], help="primary first")
    p.add_argument("--out", required=True)
    args = p.parse_args()

    examples, theirs, ckpt_sha = load_margin_set(args.examples, args.scores)
    assert sha256(args.ckpt) == ckpt_sha, "checkpoint differs from the one Chaewon scored"
    cfg = load_config(args.config)
    model = load_model(cfg, args.ckpt, "cpu")
    torch.set_float32_matmul_precision("highest")
    tokens = np.array([TOK.encode(e["text"]) for e in examples], dtype=np.int64)
    positions = np.array([e["marker_index"] - 1 for e in examples])
    balance = np.array([e["sender_balance"] for e in examples], dtype=np.float64)
    amount = np.array([e["amount"] for e in examples], dtype=np.float64)
    margin = balance - amount
    idx = history_index(examples)

    ours, states = {}, {}
    for name in CONFIGS:
        heads = [] if name == "dense" else [parse_head(name)]
        ours[name], states[name] = scores_and_states(model, tokens, positions, heads)
    check = {k: float(np.max(np.abs(ours[k] - theirs[k]))) for k in CONFIGS}
    print("score check, max abs difference:", {k: f"{v:.2e}" for k, v in check.items()}, flush=True)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    summary = dict(inputs={k: sha256(getattr(args, k)) for k in ("examples", "scores", "ckpt")},
                   score_check_max_abs=check, score_check_passed=all(v < SCORE_ATOL for v in check.values()))
    if not summary["score_check_passed"]:
        (out / "h9_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
        raise SystemExit("score check failed, stopping as pre-registered")

    acts = load(args.acts)
    fit, y = acts["fit"], acts["balance_before"].astype(np.float64)
    by_margin, slopes, corrs = [], [], []
    summary["probe"] = {}
    for layer in args.layers:
        scaler, ridge = _ridge(acts["h_pre_marker"][layer], y, fit)
        test_mae = float(np.abs(ridge.predict(scaler.transform(acts["h_pre_marker"][layer][~fit].astype(np.float32))) - y[~fit]).mean())
        est = {k: ridge.predict(scaler.transform(states[k][layer].astype(np.float16).astype(np.float32))) for k in CONFIGS}
        d = est["dense"]
        summary["probe"][layer] = dict(
            test_split_mae=test_mae,
            dense_mae=float(np.abs(d - balance).mean()),
            dense_r2=float(1 - ((d - balance) ** 2).sum() / ((balance - balance.mean()) ** 2).sum()),
            dense_mean_error=float((d - balance).mean()),
            within_history_sd={k: float(est[k][idx.reshape(len(idx), -1)].std(axis=1).mean()) for k in CONFIGS})
        for k in CONFIGS:
            err = est[k] - balance
            for m in sorted(set(margin.astype(int))):
                rows = margin == m
                by_margin.append(dict(layer=layer, config=k, margin=m, mean_error=float(err[rows].mean()),
                                      mae=float(np.abs(err[rows]).mean())))
            near = np.abs(margin) <= 5
            slopes.append(dict(layer=layer, config=k, slope_true_margin=slope(margin[near], ours[k][near]),
                               slope_estimated_margin=slope((est[k] - amount)[near], ours[k][near])))
        for j, m in enumerate(MARGINS):
            mid_dense = pair_mean(ours["dense"], idx[:, j])
            bal_dense = pair_mean(d, idx[:, j])
            for k in CONFIGS[1:]:
                dmid = pair_mean(ours[k], idx[:, j]) - mid_dense
                dbal = pair_mean(est[k], idx[:, j]) - bal_dense
                lo, hi = bootstrap_r(dbal, dmid)
                corrs.append(dict(layer=layer, margin=m, config=k, r=pearson(dbal, dmid), r_lo=lo, r_hi=hi,
                                  mean_balance_shift=float(dbal.mean()), sd_balance_shift=float(dbal.std()),
                                  mean_midpoint_shift=float(dmid.mean()), sd_midpoint_shift=float(dmid.std())))

    primary = {c["config"]: c["r"] for c in corrs if c["layer"] == args.layers[0] and c["margin"] == 2}
    summary["h9"] = dict(layer=args.layers[0], margin=2, r=primary["L2H2"],
                         r_controls={k: v for k, v in primary.items() if k != "L2H2"},
                         verdict=verdict(primary["L2H2"], [v for k, v in primary.items() if k != "L2H2"]))
    (out / "h9_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    for name, rows in [("probe_error_by_margin", by_margin), ("slopes", slopes), ("correlations", corrs)]:
        with open(out / f"{name}.csv", "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
    print(json.dumps(summary["probe"], indent=1), json.dumps(summary["h9"], indent=1), sep="\n")


if __name__ == "__main__":
    main()
