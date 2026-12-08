from .ledger import FORMAT_CHARS, PAD


class Tokenizer:
    """Character-level, with a fixed vocabulary built from the transfer format."""

    def __init__(self):
        self.chars = [PAD] + sorted(set(FORMAT_CHARS))
        self.stoi = {c: i for i, c in enumerate(self.chars)}
        self.itos = {i: c for i, c in enumerate(self.chars)}
        self.pad_id = self.stoi[PAD]

    @property
    def vocab_size(self):
        return len(self.chars)

    def encode(self, text):
        try:
            return [self.stoi[c] for c in text]
        except KeyError as e:
            raise ValueError(f"character {e.args[0]!r} is not in the vocabulary") from None

    def decode(self, ids):
        return "".join(self.itos[int(i)] for i in ids)
