import argparse
import csv
from pathlib import Path

import numpy as np
import torch

from .activations import probe_split
from .config import load_config, pick_device
from .data import load_split
from .intervene import TOK, load_model, shifted_gaps
from .ledger import _TRANSFER, LedgerConfig, replay

MAX_PAIRS = 2000
PAIR_SEED = 0


# ------------------------------------------------------------
# 1. Counterfactual ledgers
# ------------------------------------------------------------

def parse(text):
    return [dict(sender=int(m[1]), receiver=int(m[2]), amount=int(m[3]), valid=m[4] == "+",
                 amount_span=m.span(3), end=m.end()) for m in _TRANSFER.finditer(text)]


def counterfactual(text, t, cfg, rng):
    # change one earlier valid transfer into t's sender so t's correct marker flips and every earlier marker
    # stays correct; same number of digits, so every position lines up. Returns (cf_text, j, new_amount) or None
    transfers = parse(text)
    cur = transfers[t]
    for j in rng.permutation(t):
        tj = transfers[j]
        if not tj["valid"] or tj["receiver"] != cur["sender"]:
            continue
        digits = len(str(tj["amount"]))
        lo, hi = (1, 9) if digits == 1 else (10 ** (digits - 1), min(10 ** digits - 1, cfg.max_amount))
        a, b = tj["amount_span"]
        for new in rng.permutation(np.arange(lo, hi + 1)):
            if new == tj["amount"]:
                continue
            cf = text[:a] + str(new) + text[b:]
            try:
                after, _ = replay(cf[:transfers[t - 1]["end"]], cfg)
            except ValueError:
                continue  # an earlier marker would be wrong
            if (cur["amount"] <= after[-1][cur["sender"]]) != cur["valid"]:
                return cf, int(j), int(new)
    return None


def build_pairs(tokens, labels, ledger_cfg, sequences, max_pairs=MAX_PAIRS, seed=PAIR_SEED):
    rng = np.random.default_rng(seed)
    pairs = []
    for s in rng.permutation(sequences):
        text = TOK.decode(tokens[s])
        for t in range(1, len(parse(text))):
            found = counterfactual(text, t, ledger_cfg, rng)
            if found is None:
                continue
            cf, j, new = found
            pairs.append(dict(seq=int(s), t=t, j=j, new_amount=new, cf_tokens=np.array(TOK.encode(cf), dtype=np.uint8),
                              decision=int(labels["marker_idx"][s, t]) - 1, valid=parse(text)[t]["valid"]))
            if len(pairs) == max_pairs:
                return pairs
    return pairs


# ------------------------------------------------------------
# 2. Patching
# ------------------------------------------------------------

@torch.no_grad()
def patch_pair(model, orig, cf, decision, device):
    # logit gap (+ minus x) at the decision position: clean, counterfactual, and with the counterfactual
    # state pasted in at each layer
    idx = torch.as_tensor(np.stack([orig[:decision + 1], cf[:decision + 1]]), dtype=torch.long, device=device)
    logits, _, hidden = model(idx, return_hidden=True)
    gap = (logits[:, decision, TOK.stoi["+"]] - logits[:, decision, TOK.stoi["x"]]).cpu().numpy()
    pos = torch.tensor([decision], device=device)
    patched = [shifted_gaps(model, hidden[L][0], L, pos, (hidden[L][1, decision] - hidden[L][0, decision])[None])[0]
               for L in range(len(hidden))]
    return gap[0], gap[1], np.array(patched)


def run(model, tokens, pairs, device):
    rows = []
    for p in pairs:
        clean, cf, patched = patch_pair(model, tokens[p["seq"]], p["cf_tokens"], p["decision"], device)
        rows.append(dict(p, clean=clean, cf=cf, patched=patched,
                         both_right=((clean > 0) == p["valid"]) and ((cf > 0) != p["valid"])))
    return rows


def transfer_rates(rows):
    kept = [r for r in rows if r["both_right"]]
    patched = np.stack([r["patched"] for r in kept])
    cf_plus = np.array([r["cf"] > 0 for r in kept])
    switched = (patched > 0) == cf_plus[:, None]
    clean, cf = np.array([r["clean"] for r in kept]), np.array([r["cf"] for r in kept])
    moved = (patched - clean[:, None]) / (cf - clean)[:, None]
    valid = np.array([r["valid"] for r in kept])
    return dict(n=len(kept), rate=switched.mean(0), rate_valid=switched[valid].mean(0),
                rate_invalid=switched[~valid].mean(0), gap_moved=np.median(moved, 0))


# ------------------------------------------------------------
# 3. Command line
# ------------------------------------------------------------

def main():
    p = argparse.ArgumentParser(description="Patch counterfactual hidden states into the decision position, per layer")
    p.add_argument("--config", required=True)
    p.add_argument("--ckpt", required=True)
    p.add_argument("--name", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--max-pairs", type=int, default=MAX_PAIRS)
    args = p.parse_args()

    cfg = load_config(args.config)
    d = cfg["data"]
    device = pick_device(cfg["train"].get("device", "auto"))
    tokens, labels = load_split(d["out_dir"], "test", d["seq_len"])
    ledger_cfg = LedgerConfig(n_accounts=d["n_accounts"], start_balance=d["start_balance"],
                              max_amount=d["max_amount"], seq_len=d["seq_len"])
    held = np.flatnonzero(~probe_split(len(tokens)))
    pairs = build_pairs(tokens, labels, ledger_cfg, held, args.max_pairs)
    rows = run(load_model(cfg, args.ckpt, device), tokens, pairs, device)
    r = transfer_rates(rows)

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    with open(out / f"{args.name}_patching.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["layer", "n_pairs", "transfer_rate", "rate_valid", "rate_invalid", "median_gap_moved"])
        for L in range(len(r["rate"])):
            w.writerow([L, r["n"], r["rate"][L], r["rate_valid"][L], r["rate_invalid"][L], r["gap_moved"][L]])
    with open(out / f"{args.name}_pairs.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["seq", "transfer", "changed_transfer", "new_amount", "orig_valid", "both_right"])
        for row in rows:
            w.writerow([row["seq"], row["t"], row["j"], row["new_amount"], int(row["valid"]), int(row["both_right"])])

    print(f"== {args.name}: {len(pairs)} pairs built, {r['n']} with both ledgers right")
    print(f"{'layer':>5} {'transfer':>9} {'valid':>7} {'invalid':>8} {'gap moved':>10}")
    for L in range(len(r["rate"])):
        print(f"{L:>5} {r['rate'][L]:>9.3f} {r['rate_valid'][L]:>7.3f} {r['rate_invalid'][L]:>8.3f} {r['gap_moved'][L]:>10.3f}")


if __name__ == "__main__":
    main()
