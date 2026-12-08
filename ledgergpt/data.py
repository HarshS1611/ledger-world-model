import argparse
import json
from dataclasses import asdict, fields, replace
from pathlib import Path

import numpy as np

from .config import load_config
from .ledger import LedgerConfig, generate_sequences
from .tokenizer import Tokenizer

SPLITS = ("train", "val", "test")


def ledger_config(data_cfg):
    names = {f.name for f in fields(LedgerConfig)}
    return LedgerConfig(**{k: v for k, v in data_cfg.items() if k in names})


def split_seeds(base_seed):
    # independent streams, so train, val and test are not the same sequences
    children = np.random.SeedSequence(base_seed).spawn(len(SPLITS))
    return {s: int(c.generate_state(1)[0]) for s, c in zip(SPLITS, children)}


def to_arrays(seqs, cfg, tokenizer):
    n = len(seqs)
    t_max = max((len(s.valid) for s in seqs), default=0)
    dtype = np.int16 if cfg.n_accounts * cfg.start_balance < 2**15 else np.int32
    tokens = np.array([tokenizer.encode(s.text) for s in seqs], dtype=np.uint8).reshape(n, cfg.seq_len)
    balances = np.full((n, t_max, cfg.n_accounts), -1, dtype=dtype)
    semicolon_idx = np.full((n, t_max), -1, dtype=np.int16)
    marker_idx = np.full((n, t_max), -1, dtype=np.int16)
    valid = np.full((n, t_max), -1, dtype=np.int8)  # 1 valid, 0 invalid, -1 no transfer here
    n_transfers = np.zeros(n, dtype=np.int32)
    for i, s in enumerate(seqs):
        k = len(s.valid)
        balances[i, :k] = s.balances
        semicolon_idx[i, :k] = s.semicolon_idx
        marker_idx[i, :k] = s.marker_idx
        valid[i, :k] = s.valid
        n_transfers[i] = k
    labels = dict(balances=balances, semicolon_idx=semicolon_idx, marker_idx=marker_idx,
                  valid=valid, n_transfers=n_transfers)
    return tokens, labels


def generate_data(data_cfg):
    base = ledger_config(data_cfg)
    tokenizer = Tokenizer()
    out = Path(data_cfg["out_dir"])
    out.mkdir(parents=True, exist_ok=True)
    seeds = split_seeds(base.seed)
    meta = {"ledger": asdict(base), "vocab": tokenizer.chars, "split_seeds": seeds, "n_sequences": {}}
    for split in SPLITS:
        n = int(data_cfg[f"n_{split}"])
        seqs = generate_sequences(replace(base, seed=seeds[split]), n)
        tokens, labels = to_arrays(seqs, base, tokenizer)
        tokens.tofile(out / f"{split}.bin")
        np.savez(out / f"{split}_labels.npz", **labels)
        meta["n_sequences"][split] = n
    (out / "meta.json").write_text(json.dumps(meta, indent=2))
    return out


def load_split(out_dir, split, seq_len):
    """Returns (tokens (n, seq_len) uint8, labels dict of numpy arrays)."""
    out = Path(out_dir)
    tokens = np.fromfile(out / f"{split}.bin", dtype=np.uint8).reshape(-1, seq_len)
    with np.load(out / f"{split}_labels.npz") as f:
        labels = {k: f[k] for k in f.files}
    return tokens, labels


def main():
    p = argparse.ArgumentParser(description="Generate the train/val/test ledger data for a config")
    p.add_argument("--config", required=True)
    cfg = load_config(p.parse_args().config)
    out = generate_data(cfg["data"])
    print(f"wrote {', '.join(SPLITS)} to {out}")


if __name__ == "__main__":
    main()
