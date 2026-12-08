import re
import numpy as np
from ledgergpt.config import load_config
from ledgergpt.data import load_split
from ledgergpt.tokenizer import Tokenizer

cfg = load_config("configs/s1m.yaml")
d = cfg["data"]
tokens, _ = load_split(d["out_dir"], "test", d["seq_len"])
tok = Tokenizer()
pat = re.compile(r"A(\d+)>A(\d+):(\d+)([+x]);")

rows = []  # (amount, true_valid)
for row in tokens:
    text = "".join(tok.itos[int(i)] for i in row)
    for m in pat.finditer(text):
        rows.append((int(m[3]), m[4] == "+"))
amount = np.array([r[0] for r in rows])
valid = np.array([r[1] for r in rows])
print(f"transfers: {len(rows)} | valid: {valid.sum()} | invalid: {(~valid).sum()}")

def report(name, pred_valid):
    va = (pred_valid[valid] == True).mean()
    ia = (pred_valid[~valid] == False).mean()
    print(f"{name:<22} valid {va:.4f}  invalid {ia:.4f}  balanced {(va + ia) / 2:.4f}")

report("always +", np.ones_like(valid))
for t in (30, 40, 50, 60, 70):
    report(f"amount <= {t}", amount <= t)