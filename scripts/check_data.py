import re
import numpy as np
from ledgergpt.ledger import LedgerConfig, generate_sequence, generate_sequences

cfg = LedgerConfig(seed=0)
pat = re.compile(r"A(\d+)>A(\d+):(\d+)([+x]);")

# 1. One sequence: what does it look like?
seq = generate_sequence(cfg, np.random.default_rng(0))
print("text start:", seq.text[:120])
print("balances shape:", seq.balances.shape, "| valid shape:", seq.valid.shape)
print()

# 2. First 20 transfers, recomputed independently (don't trust the generator)
bal = [cfg.start_balance] * cfg.n_accounts
matches = list(pat.finditer(seq.text))
print("complete transfers in sequence:", len(matches))
for i, m in enumerate(matches[:20]):
    s, r, amt, mark = int(m[1]), int(m[2]), int(m[3]), m[4]
    before = bal[s]
    ok = amt <= before
    if ok:
        bal[s] -= amt
        bal[r] += amt
    flag = "" if (mark == "+") == ok else "   <-- MISMATCH"
    print(f"{i:2d}  {m[0]:<12} A{s} had {before:3d}, sends {amt:2d} -> expect {'+' if ok else 'x'}{flag}")
print()

# 3. Same check on 500 sequences, automatically
seqs = generate_sequences(cfg, 500)
total = invalid = mismatches = 0
for sq in seqs:
    bal = [cfg.start_balance] * cfg.n_accounts
    for m in pat.finditer(sq.text):
        s, r, amt, mark = int(m[1]), int(m[2]), int(m[3]), m[4]
        ok = amt <= bal[s]
        if ok:
            bal[s] -= amt
            bal[r] += amt
        total += 1
        invalid += mark == "x"
        mismatches += (mark == "+") != ok
print(f"transfers: {total} | invalid share: {invalid/total:.3f} | mismatches: {mismatches}")