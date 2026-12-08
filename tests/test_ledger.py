import re

import numpy as np
import pytest

from ledgergpt.ledger import PAD, LedgerConfig, generate_sequence, generate_sequences, replay

CFG = LedgerConfig(seq_len=256, seed=1)
PARSE = re.compile(r"A(\d+)>A(\d+):(\d+)([+x]);")


@pytest.fixture(scope="module")
def seqs():
    return generate_sequences(CFG, 200)


def test_replaying_the_text_reproduces_the_saved_balances(seqs):
    for s in seqs:
        balances, valid = replay(s.text, CFG)
        assert np.array_equal(balances, s.balances)
        assert np.array_equal(valid, s.valid)


def test_balances_never_go_negative(seqs):
    assert all(s.balances.min() >= 0 for s in seqs)


def test_total_money_is_conserved(seqs):
    assert all((s.balances.sum(axis=1) == CFG.n_accounts * CFG.start_balance).all() for s in seqs)


def test_invalid_transfers_do_not_change_balances(seqs):
    checked = 0
    for s in seqs:
        for j in np.flatnonzero(~s.valid):
            before = np.full(CFG.n_accounts, CFG.start_balance) if j == 0 else s.balances[j - 1]
            assert np.array_equal(s.balances[j], before)
            checked += 1
    assert checked > 0


def test_valid_transfers_move_exactly_the_amount(seqs):
    for s in seqs[:50]:
        for j, m in enumerate(PARSE.finditer(s.text)):
            sender, receiver, amount = int(m.group(1)), int(m.group(2)), int(m.group(3))
            before = np.full(CFG.n_accounts, CFG.start_balance) if j == 0 else s.balances[j - 1]
            delta = s.balances[j] - before
            if s.valid[j]:
                assert delta[sender] == -amount and delta[receiver] == amount and delta.sum() == 0
            else:
                assert amount > before[sender]


def test_label_indices_point_at_the_right_characters(seqs):
    for s in seqs:
        assert all(s.text[i] == ";" for i in s.semicolon_idx)
        assert all(s.text[i] == ("+" if ok else "x") for i, ok in zip(s.marker_idx, s.valid))
        assert np.array_equal(s.marker_idx + 1, s.semicolon_idx)


def test_every_semicolon_in_the_text_is_labelled(seqs):
    for s in seqs[:50]:
        assert [i for i, c in enumerate(s.text) if c == ";"] == list(s.semicolon_idx)


def test_sequences_are_exactly_seq_len_and_padded_on_the_right(seqs):
    for s in seqs:
        assert len(s.text) == CFG.seq_len
        body = s.text.rstrip(PAD)
        assert PAD not in body and body.endswith(";")


def test_sender_and_receiver_always_differ(seqs):
    for s in seqs[:50]:
        assert all(m.group(1) != m.group(2) for m in PARSE.finditer(s.text))


def test_amounts_stay_between_1_and_max_amount(seqs):
    amounts = [int(m.group(3)) for s in seqs for m in PARSE.finditer(s.text)]
    assert min(amounts) >= 1 and max(amounts) <= CFG.max_amount


def test_account_ids_stay_below_n_accounts(seqs):
    ids = {int(g) for s in seqs for m in PARSE.finditer(s.text) for g in m.group(1, 2)}
    assert ids <= set(range(CFG.n_accounts))


def test_the_same_seed_gives_identical_output():
    a, b = generate_sequences(CFG, 20), generate_sequences(CFG, 20)
    for x, y in zip(a, b):
        assert x.text == y.text and np.array_equal(x.balances, y.balances)


def test_different_seeds_give_different_output():
    a = generate_sequences(LedgerConfig(seq_len=256, seed=1), 5)
    b = generate_sequences(LedgerConfig(seq_len=256, seed=2), 5)
    assert [s.text for s in a] != [s.text for s in b]


def test_sequences_within_one_run_differ(seqs):
    assert len({s.text for s in seqs}) == len(seqs)


def test_invalid_transfers_appear_at_roughly_the_configured_fraction(seqs):
    valid = np.concatenate([s.valid for s in seqs])
    assert abs((~valid).mean() - CFG.invalid_fraction) < 0.02


def test_invalid_fraction_zero_gives_no_invalid_transfers():
    seqs = generate_sequences(LedgerConfig(invalid_fraction=0.0, seed=4), 30)
    assert all(s.valid.all() for s in seqs)


def test_invalid_fraction_one_gives_only_invalid_transfers():
    seqs = generate_sequences(LedgerConfig(invalid_fraction=1.0, seed=4), 30)
    assert all((~s.valid).all() for s in seqs)
    assert all((s.balances == CFG.start_balance).all() for s in seqs)


def test_replay_rejects_a_marker_that_disagrees_with_the_balance(seqs):
    s = next(s for s in seqs if (~s.valid).any())
    i = int(s.marker_idx[np.flatnonzero(~s.valid)[0]])
    tampered = s.text[:i] + "+" + s.text[i + 1:]
    with pytest.raises(ValueError, match="disagrees"):
        replay(tampered, CFG)


def test_replay_rejects_malformed_text():
    with pytest.raises(ValueError, match="malformed"):
        replay("A1>A2:5;", CFG)
    with pytest.raises(ValueError, match="after padding"):
        replay("A1>A2:5+;" + PAD + "A1>A2:5+;", CFG)


def test_more_than_ten_accounts_use_multi_digit_ids():
    cfg = LedgerConfig(n_accounts=12, seq_len=256, seed=5)
    seqs = generate_sequences(cfg, 30)
    assert any("A11" in s.text for s in seqs)
    for s in seqs:
        assert np.array_equal(replay(s.text, cfg)[0], s.balances)


def test_small_balances_still_obey_the_rules():
    cfg = LedgerConfig(n_accounts=3, start_balance=2, max_amount=5, invalid_fraction=0.3, seq_len=128, seed=6)
    for s in generate_sequences(cfg, 50):
        assert s.balances.min() >= 0
        assert np.array_equal(replay(s.text, cfg)[0], s.balances)


def test_start_balance_above_max_amount_falls_back_to_valid_transfers():
    cfg = LedgerConfig(start_balance=200, max_amount=99, invalid_fraction=1.0, seq_len=128, seed=7)
    seq = generate_sequence(cfg, np.random.default_rng(7))
    assert seq.valid[0]  # nobody can be asked for too much yet, so the first transfer cannot be invalid
    assert np.array_equal(replay(seq.text, cfg)[0], seq.balances)


@pytest.mark.parametrize("kwargs", [dict(n_accounts=1), dict(seq_len=5), dict(invalid_fraction=1.5), dict(start_balance=0)])
def test_bad_configs_are_rejected(kwargs):
    with pytest.raises(ValueError):
        LedgerConfig(**kwargs)
