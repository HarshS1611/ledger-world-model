import pytest

from ledgergpt.ledger import FORMAT_CHARS, PAD, LedgerConfig, generate_sequences
from ledgergpt.tokenizer import Tokenizer


def test_text_round_trips_exactly():
    tok = Tokenizer()
    for s in generate_sequences(LedgerConfig(seq_len=256, seed=1), 50):
        assert tok.decode(tok.encode(s.text)) == s.text


def test_every_vocabulary_character_round_trips():
    tok = Tokenizer()
    assert tok.decode(tok.encode("".join(tok.chars))) == "".join(tok.chars)


def test_the_vocabulary_is_the_format_characters_plus_pad():
    tok = Tokenizer()
    assert set(tok.chars) == set(FORMAT_CHARS) | {PAD}
    assert tok.vocab_size == len(set(FORMAT_CHARS)) + 1 == len(tok.chars)


def test_pad_has_id_zero():
    tok = Tokenizer()
    assert tok.pad_id == 0 and tok.encode(PAD) == [0]


def test_the_vocabulary_is_fixed_and_does_not_depend_on_data():
    assert Tokenizer().chars == Tokenizer().chars


def test_ids_fit_in_a_byte():
    assert Tokenizer().vocab_size < 256


def test_a_character_outside_the_format_is_rejected():
    with pytest.raises(ValueError, match="not in the vocabulary"):
        Tokenizer().encode("A1>A2:5+;?")
