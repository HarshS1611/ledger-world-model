import re
from dataclasses import dataclass

import numpy as np

# every character the format can contain; the tokenizer builds its vocabulary from this
FORMAT_CHARS = "A0123456789>:+x;"
PAD = "_"
VALID_MARK, INVALID_MARK = "+", "x"

_TRANSFER = re.compile(r"A(\d+)>A(\d+):(\d+)([+x]);")


@dataclass
class LedgerConfig:
    n_accounts: int = 8
    start_balance: int = 50
    max_amount: int = 99
    invalid_fraction: float = 0.1
    seq_len: int = 256
    seed: int = 0

    def __post_init__(self):
        if self.n_accounts < 2:
            raise ValueError("n_accounts must be at least 2 (sender and receiver differ)")
        if self.start_balance < 1 or self.max_amount < 1:
            raise ValueError("start_balance and max_amount must be at least 1")
        if not 0.0 <= self.invalid_fraction <= 1.0:
            raise ValueError("invalid_fraction must be between 0 and 1")
        if self.seq_len < self.longest_transfer():
            raise ValueError(f"seq_len {self.seq_len} cannot hold one transfer ({self.longest_transfer()} characters)")

    def longest_transfer(self):
        # "A" + id + ">" + "A" + id + ":" + amount + marker + ";"
        id_digits = len(str(self.n_accounts - 1))
        return 6 + 2 * id_digits + len(str(self.max_amount))


@dataclass
class Sequence:
    text: str                    # exactly seq_len characters, right-padded with PAD
    balances: np.ndarray         # (n_transfers, n_accounts): every balance after each ';'
    semicolon_idx: np.ndarray    # (n_transfers,): character index of each ';'
    marker_idx: np.ndarray       # (n_transfers,): character index of each '+' or 'x'
    valid: np.ndarray            # (n_transfers,) bool


def format_transfer(sender, receiver, amount, ok):
    return f"A{sender}>A{receiver}:{amount}{VALID_MARK if ok else INVALID_MARK};"


def _draw_transfer(cfg, balances, rng):
    # invalid transfers are drawn on purpose, at invalid_fraction, not left to chance
    if rng.random() < cfg.invalid_fraction:
        poor = np.flatnonzero(balances < cfg.max_amount)  # these senders can be asked for too much
        if len(poor) > 0:
            sender = int(rng.choice(poor))
            amount = int(rng.integers(balances[sender] + 1, cfg.max_amount + 1))
            return sender, _other(cfg, sender, rng), amount, False
    funded = np.flatnonzero(balances >= 1)
    sender = int(rng.choice(funded))
    amount = int(rng.integers(1, min(int(balances[sender]), cfg.max_amount) + 1))
    return sender, _other(cfg, sender, rng), amount, True


def _other(cfg, sender, rng):
    receiver = int(rng.integers(0, cfg.n_accounts - 1))
    return receiver + 1 if receiver >= sender else receiver


def generate_sequence(cfg, rng):
    balances = np.full(cfg.n_accounts, cfg.start_balance, dtype=np.int64)
    parts, snapshots, semicolons, markers, valid = [], [], [], [], []
    pos = 0
    while True:
        sender, receiver, amount, ok = _draw_transfer(cfg, balances, rng)
        text = format_transfer(sender, receiver, amount, ok)
        if pos + len(text) > cfg.seq_len:
            break
        if ok:
            balances[sender] -= amount
            balances[receiver] += amount
        parts.append(text)
        snapshots.append(balances.copy())
        markers.append(pos + len(text) - 2)
        semicolons.append(pos + len(text) - 1)
        valid.append(ok)
        pos += len(text)
    return Sequence(
        text="".join(parts) + PAD * (cfg.seq_len - pos),
        balances=np.array(snapshots, dtype=np.int64).reshape(-1, cfg.n_accounts),
        semicolon_idx=np.array(semicolons, dtype=np.int64),
        marker_idx=np.array(markers, dtype=np.int64),
        valid=np.array(valid, dtype=bool),
    )


def generate_sequences(cfg, n):
    rng = np.random.default_rng(cfg.seed)
    return [generate_sequence(cfg, rng) for _ in range(n)]


def replay(text, cfg):
    """Parse a transfer text and recompute the balances from start_balance.

    Independent of the generator: it only reads the text. Returns (balances, valid)
    with the same meaning as Sequence.balances and Sequence.valid, and raises
    ValueError if a marker disagrees with the balances or the text is malformed.
    """
    balances = np.full(cfg.n_accounts, cfg.start_balance, dtype=np.int64)
    snapshots, valid = [], []
    pos = 0
    while pos < len(text) and text[pos] != PAD:
        m = _TRANSFER.match(text, pos)
        if m is None:
            raise ValueError(f"malformed transfer at character {pos}: {text[pos:pos + 12]!r}")
        sender, receiver, amount = int(m.group(1)), int(m.group(2)), int(m.group(3))
        ok = m.group(4) == VALID_MARK
        if sender == receiver:
            raise ValueError(f"sender equals receiver at character {pos}")
        if ok != (amount <= balances[sender]):
            raise ValueError(f"marker at character {m.end() - 2} disagrees with the balance")
        if ok:
            balances[sender] -= amount
            balances[receiver] += amount
        snapshots.append(balances.copy())
        valid.append(ok)
        pos = m.end()
    if set(text[pos:]) - {PAD}:
        raise ValueError("text continues after padding")
    return np.array(snapshots, dtype=np.int64).reshape(-1, cfg.n_accounts), np.array(valid, dtype=bool)
