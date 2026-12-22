import csv
from pathlib import Path

from ledgergpt.config import load_config
from ledgergpt.data import load_split
from ledgergpt.intervene import TOK
from ledgergpt.ledger import LedgerConfig, replay
from ledgergpt.patching import parse

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "results" / "pairs"
RUNS = {
    "1M-seed0": "results/patching/1M_pairs.csv",
    "1M-seed1": "results/seeds/patching/1M-seed1_pairs.csv",
    "1M-seed2": "results/seeds/patching/1M-seed2_pairs.csv",
    "3M-seed0": "results/patching/3M_pairs.csv",
    "3M-seed1": "results/seeds/patching/3M-seed1_pairs.csv",
    "3M-seed2": "results/seeds/patching/3M-seed2_pairs.csv",
}
COLUMNS = ["pair", "test_sequence", "transfer", "changed_transfer", "old_amount", "new_amount",
           "original_marker", "counterfactual_marker", "decision_position", "model_right_in_both",
           "original_ledger", "counterfactual_ledger"]


def build(row, texts, ledger_cfg):
    text = texts[int(row["seq"])]
    t, j, new = int(row["transfer"]), int(row["changed_transfer"]), int(row["new_amount"])
    transfers = parse(text)
    a, b = transfers[j]["amount_span"]
    cut = transfers[t]["end"]
    orig, cf = text[:cut], (text[:a] + str(new) + text[b:])[:cut]
    assert len(orig) == len(cf) and orig[:a] == cf[:a] and orig[b:] == cf[b:] and orig[a:b] != cf[a:b]
    # the counterfactual must replay cleanly up to t, with only t's marker flipped
    balances, _ = replay(cf[:transfers[t - 1]["end"]], ledger_cfg)
    cur = transfers[t]
    cf_valid = cur["amount"] <= balances[-1][cur["sender"]]
    assert cf_valid != cur["valid"] and int(row["orig_valid"]) == cur["valid"]
    mark = lambda ok: "+" if ok else "x"
    cf = cf[:cut - 2] + mark(cf_valid) + cf[cut - 1:]
    return dict(test_sequence=row["seq"], transfer=t, changed_transfer=j, old_amount=transfers[j]["amount"],
                new_amount=new, original_marker=mark(cur["valid"]), counterfactual_marker=mark(cf_valid),
                decision_position=cut - 3, model_right_in_both=row["both_right"],
                original_ledger=orig, counterfactual_ledger=cf)


def main():
    d = load_config(ROOT / "configs" / "s1m.yaml")["data"]
    tokens, _ = load_split(ROOT / d["out_dir"], "test", d["seq_len"])
    texts = [TOK.decode(row) for row in tokens]
    ledger_cfg = LedgerConfig(n_accounts=d["n_accounts"], start_balance=d["start_balance"],
                              max_amount=d["max_amount"], seq_len=d["seq_len"])
    OUT.mkdir(parents=True, exist_ok=True)
    for name, src in RUNS.items():
        with open(ROOT / src, newline="") as f:
            rows = list(csv.DictReader(f))
        with open(OUT / f"{name}_pairs.csv", "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=COLUMNS)
            w.writeheader()
            for i, row in enumerate(rows):
                w.writerow(dict(pair=i, **build(row, texts, ledger_cfg)))
        kept = sum(r["both_right"] == "1" for r in rows)
        print(f"{name}: {len(rows)} pairs, {kept} right in both ledgers")


if __name__ == "__main__":
    main()
