from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def data_cfg(tmp_path):
    return dict(out_dir=str(tmp_path / "data"), seed=3, n_accounts=8, start_balance=50, max_amount=99,
                invalid_fraction=0.1, seq_len=128, n_train=64, n_val=16, n_test=24)
