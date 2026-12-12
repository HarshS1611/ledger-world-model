import argparse
from pathlib import Path

import numpy as np
import torch

from .config import load_config, pick_device
from .data import load_split
from .ledger import _TRANSFER
from .model import build_model
from .tokenizer import Tokenizer

N_FIT = 1600  # of 2000 test sequences; the rest are held out (SPEC.md)
SPLIT_SEED = 0


# ------------------------------------------------------------
# 1. Labels for every transfer
# ------------------------------------------------------------

def transfer_labels(tokens, labels, tokenizer, start_balance):
    rows = dict(seq=[], k=[], sender=[], receiver=[], amount=[], valid=[],
                balance_before=[], sent_so_far=[], received_so_far=[])
    n_accounts = labels["balances"].shape[2]
    for i, row in enumerate(tokens):
        text = tokenizer.decode(row)
        sent = np.zeros(n_accounts, dtype=np.int64)
        recv = np.zeros(n_accounts, dtype=np.int64)
        bal = np.full(n_accounts, start_balance, dtype=np.int64)
        for k, m in enumerate(_TRANSFER.finditer(text)):
            s, r, amt, ok = int(m[1]), int(m[2]), int(m[3]), m[4] == "+"
            rows["seq"].append(i); rows["k"].append(k)
            rows["sender"].append(s); rows["receiver"].append(r); rows["amount"].append(amt); rows["valid"].append(ok)
            rows["balance_before"].append(bal[s])
            rows["sent_so_far"].append(sent[s]); rows["received_so_far"].append(recv[s])
            if ok:
                sent[s] += amt
                recv[r] += amt
            bal = labels["balances"][i, k].astype(np.int64)  # balances after this transfer
    out = {key: np.array(v) for key, v in rows.items()}
    out["valid"] = out["valid"].astype(bool)
    return out


def probe_split(n_sequences, n_fit=N_FIT, seed=SPLIT_SEED):
    n_fit = min(n_fit, round(0.8 * n_sequences))
    order = np.random.default_rng(seed).permutation(n_sequences)
    fit = np.zeros(n_sequences, dtype=bool)
    fit[order[:n_fit]] = True
    return fit


# ------------------------------------------------------------
# 2. Hidden states at the probed positions
# ------------------------------------------------------------

@torch.no_grad()
def collect(model, tokens, seq, positions, batch_size=64, device="cpu"):
    model.eval()
    out = None
    for start in range(0, len(tokens), batch_size):
        batch = torch.as_tensor(tokens[start:start + batch_size], dtype=torch.long, device=device)
        _, _, hidden = model(batch, return_hidden=True)
        rows = np.flatnonzero((seq >= start) & (seq < start + len(batch)))
        b = torch.as_tensor(seq[rows] - start, device=device)
        t = torch.as_tensor(positions[rows], device=device)
        if out is None:
            out = np.zeros((len(hidden), len(seq), hidden[0].shape[-1]), dtype=np.float16)
        for layer, h in enumerate(hidden):
            out[layer, rows] = h[b, t].float().cpu().numpy()
    return out


def extract(cfg, ckpt_path=None, split="test", batch_size=64, seed=0):
    # ckpt_path=None: untrained baseline with the same architecture
    dcfg = cfg["data"]
    device = pick_device(cfg["train"].get("device", "auto"))
    tokenizer = Tokenizer()
    tokens, labels = load_split(dcfg["out_dir"], split, dcfg["seq_len"])

    torch.manual_seed(seed)
    model = build_model(cfg["model"], tokenizer.vocab_size).to(device)
    if ckpt_path is not None:
        model.load_state_dict(torch.load(ckpt_path, map_location=device, weights_only=True)["model"])

    t = transfer_labels(tokens, labels, tokenizer, dcfg["start_balance"])
    marker = labels["marker_idx"][t["seq"], t["k"]].astype(np.int64)
    semicolon = labels["semicolon_idx"][t["seq"], t["k"]].astype(np.int64)
    fit_seq = probe_split(len(tokens))

    return dict(
        # the position before the marker is where the model decides between '+' and 'x'
        h_pre_marker=collect(model, tokens, t["seq"], marker - 1, batch_size, device),
        h_semicolon=collect(model, tokens, t["seq"], semicolon, batch_size, device),
        balances_after=labels["balances"][t["seq"], t["k"]].astype(np.int64),
        fit=fit_seq[t["seq"]],
        fit_sequences=fit_seq,
        **t,
    )


def save(path, acts):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, **acts)


def load(path):
    with np.load(path) as f:
        return {k: f[k] for k in f.files}


def main():
    p = argparse.ArgumentParser(description="Save hidden states and labels for the probes")
    p.add_argument("--config", required=True)
    p.add_argument("--ckpt", help="trained checkpoint; leave out for the untrained baseline")
    p.add_argument("--out", required=True, help="output .npz path")
    p.add_argument("--split", default="test")
    args = p.parse_args()
    acts = extract(load_config(args.config), args.ckpt, args.split)
    save(args.out, acts)
    n_layers, n_rows, width = acts["h_pre_marker"].shape
    print(f"wrote {args.out}: {n_rows} transfers, {n_layers} layers x {width} | "
          f"fit sequences {acts['fit_sequences'].sum()}, held out {(~acts['fit_sequences']).sum()}")


if __name__ == "__main__":
    main()
