import fnmatch
import inspect
import shutil
from pathlib import Path

import huggingface_hub as hf
import pytest
import yaml

from ledgergpt import hub
from ledgergpt.config import load_config
from ledgergpt.data import SPLITS, generate_data

from conftest import ROOT


class FakeHub:
    """Stands in for the Hugging Face servers by keeping uploads in a local folder.

    It copies files the way upload_folder and snapshot_download are documented to, so it checks
    hub.py's own logic. Whether the real service behaves the same has not been tested here."""

    def __init__(self, root):
        self.root = Path(root)
        self.created, self.tokens = [], []

    def repo_dir(self, repo_id, repo_type):
        return self.root / repo_type / repo_id

    def install(self, monkeypatch):
        fake = self

        class Api:
            def __init__(self, token=None):
                fake.tokens.append(token)

            def create_repo(self, repo_id, repo_type, exist_ok, private):
                fake.created.append((repo_id, repo_type, private))

            def upload_folder(self, repo_id, repo_type, folder_path, path_in_repo, allow_patterns, commit_message):
                for f in Path(folder_path).rglob("*"):
                    rel = f.relative_to(folder_path).as_posix()
                    if f.is_file() and any(fnmatch.fnmatch(rel, p) for p in allow_patterns):
                        dest = fake.repo_dir(repo_id, repo_type) / path_in_repo / rel
                        dest.parent.mkdir(parents=True, exist_ok=True)
                        shutil.copy(f, dest)

        def snapshot_download(repo_id, repo_type, local_dir, allow_patterns, token=None):
            fake.tokens.append(token)
            base = fake.repo_dir(repo_id, repo_type)
            for f in base.rglob("*"):
                rel = f.relative_to(base).as_posix()
                if f.is_file() and any(fnmatch.fnmatch(rel, p) for p in allow_patterns):
                    dest = Path(local_dir) / rel
                    dest.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copy(f, dest)

        monkeypatch.setattr(hub, "HfApi", Api)
        monkeypatch.setattr(hub, "snapshot_download", snapshot_download)
        return Api, snapshot_download


@pytest.fixture
def fake(tmp_path, monkeypatch):
    f = FakeHub(tmp_path / "hf")
    f.api, f.download = f.install(monkeypatch)
    return f


@pytest.fixture
def cfg(tmp_path, data_cfg):
    return dict(data=data_cfg, train=dict(out_dir=str(tmp_path / "runs" / "r1")),
                hub=dict(data_repo="me/data", model_repo="me/models", private=True))


def make_run(cfg, text="weights"):
    run = Path(cfg["train"]["out_dir"])
    run.mkdir(parents=True, exist_ok=True)
    (run / "ckpt.pt").write_bytes(text.encode())
    (run / "log.csv").write_text("step,train_loss\n1,2.0\n")
    return run


def test_data_survives_a_push_and_a_pull(cfg, fake):
    out = generate_data(cfg["data"])
    before = {f.name: f.read_bytes() for f in out.iterdir()}
    hub.push_data(cfg)
    shutil.rmtree(out)
    hub.pull_data(cfg)
    assert {f.name: f.read_bytes() for f in out.iterdir()} == before
    assert {f"{s}.bin" for s in SPLITS} <= set(before) and "meta.json" in before


def test_only_data_files_are_uploaded(cfg, fake):
    out = generate_data(cfg["data"])
    (out / "notes.txt").write_text("not data")
    hub.push_data(cfg)
    uploaded = {f.name for f in (fake.repo_dir("me/data", "dataset") / out.name).iterdir()}
    assert "notes.txt" not in uploaded and "train.bin" in uploaded


def test_new_repos_are_private_unless_the_config_says_otherwise(cfg, fake):
    generate_data(cfg["data"])
    hub.push_data(cfg)
    assert fake.created == [("me/data", "dataset", True)]
    cfg["hub"]["private"] = False
    hub.push_data(cfg)
    assert fake.created[-1] == ("me/data", "dataset", False)


def test_private_is_the_default_when_the_config_does_not_say(cfg, fake):
    generate_data(cfg["data"])
    del cfg["hub"]["private"]
    hub.push_data(cfg)
    assert fake.created[0][2] is True


def test_a_run_is_uploaded_with_its_config(cfg, fake):
    make_run(cfg)
    hub.push_run(cfg)
    run_repo = fake.repo_dir("me/models", "model") / "r1"
    assert {f.name for f in run_repo.iterdir()} == {"ckpt.pt", "log.csv", "config.yaml"}
    assert yaml.safe_load((run_repo / "config.yaml").read_text()) == cfg


def test_a_run_survives_a_push_and_a_pull(cfg, fake):
    run = make_run(cfg, "checkpoint bytes")
    hub.push_run(cfg)
    shutil.rmtree(run)
    hub.pull_run(cfg)
    assert (run / "ckpt.pt").read_bytes() == b"checkpoint bytes"
    assert (run / "log.csv").read_text().startswith("step,train_loss")


def test_two_runs_in_one_repo_do_not_overwrite_each_other(cfg, fake, tmp_path):
    make_run(cfg, "first")
    hub.push_run(cfg)
    other = dict(cfg, train=dict(out_dir=str(tmp_path / "runs" / "r2")))
    make_run(other, "second")
    hub.push_run(other)
    base = fake.repo_dir("me/models", "model")
    assert (base / "r1" / "ckpt.pt").read_bytes() == b"first" and (base / "r2" / "ckpt.pt").read_bytes() == b"second"


def test_pulling_a_run_that_was_never_pushed_leaves_nothing_behind(cfg, fake):
    hub.pull_run(cfg)
    assert not (Path(cfg["train"]["out_dir"]) / "ckpt.pt").exists()


def test_the_token_is_passed_on(cfg, fake):
    generate_data(cfg["data"])
    hub.push_data(cfg, token="t-123")
    hub.pull_data(cfg, token="t-456")
    assert fake.tokens == ["t-123", "t-456"]


@pytest.mark.parametrize("fn, key", [(hub.push_data, "data_repo"), (hub.pull_data, "data_repo"),
                                     (hub.push_run, "model_repo"), (hub.pull_run, "model_repo")])
def test_a_missing_repo_id_is_reported_by_name(cfg, fake, fn, key):
    cfg["hub"][key] = None
    with pytest.raises(ValueError, match=f"hub.{key}"):
        fn(cfg)


def test_the_command_line_explains_a_missing_repo_id(tmp_path, monkeypatch):
    path = tmp_path / "c.yaml"
    path.write_text(yaml.safe_dump(dict(data={}, train={}, hub={"data_repo": None})))
    monkeypatch.setattr("sys.argv", ["hub", "push-data", "--config", str(path)])
    with pytest.raises(SystemExit, match="hub.data_repo"):
        hub.main()


def test_the_fake_accepts_only_parameters_the_real_library_has(fake):
    real = {
        "create_repo": set(inspect.signature(hf.HfApi.create_repo).parameters),
        "upload_folder": set(inspect.signature(hf.HfApi.upload_folder).parameters),
        "snapshot_download": set(inspect.signature(hf.snapshot_download).parameters),
    }
    assert set(inspect.signature(fake.api.create_repo).parameters) - {"self"} <= real["create_repo"]
    assert set(inspect.signature(fake.api.upload_folder).parameters) - {"self"} <= real["upload_folder"]
    assert set(inspect.signature(fake.download).parameters) <= real["snapshot_download"]


@pytest.mark.parametrize("path", sorted((ROOT / "configs").glob("*.yaml")), ids=lambda p: p.stem)
def test_every_config_has_a_hub_section_that_is_private_by_default(path):
    h = load_config(path)["hub"]
    assert {"data_repo", "model_repo", "private"} <= set(h) and h["private"] is True


def test_a_run_interrupted_and_resumed_from_the_hub_matches_an_uninterrupted_run(tmp_path, data_cfg, fake, monkeypatch, capsys):
    # the Kaggle case: a session ends, a new one pulls the checkpoint from Hugging Face and carries on
    from ledgergpt import train as train_mod
    from test_train import StubModel, state_equal

    generate_data(data_cfg)
    monkeypatch.setattr(train_mod, "build_model", StubModel)

    def make(name, **over):
        return dict(data=data_cfg, model=dict(n_layer=1, n_head=1, n_embd=16, dropout=0.0, block_size=data_cfg["seq_len"]),
                    train=dict(dict(seed=0, device="cpu", batch_size=8, lr=0.01, weight_decay=0.0, max_steps=20, eval_interval=5,
                               eval_iters=2, log_interval=5, ckpt_interval=10, out_dir=str(tmp_path / name)), **over),
                    hub=dict(model_repo="me/models", private=True))

    uninterrupted = train_mod.train(make("full"))

    first = make("session1", max_steps=10)
    train_mod.train(first)
    hub.push_run(first)

    second = make("session1")  # a new session: same run name, nothing on disk, 20 steps wanted
    shutil.rmtree(tmp_path / "session1")
    hub.pull_run(second)
    import torch
    assert torch.load(tmp_path / "session1" / "ckpt.pt", weights_only=True)["step"] == 10  # it really came from the hub
    resumed = train_mod.train(second)
    assert "resumed from step 10" in capsys.readouterr().out  # and training used it
    assert state_equal(uninterrupted.state_dict(), resumed.state_dict())


def test_the_command_line_reports_a_missing_repo_without_a_traceback(cfg, fake, monkeypatch, tmp_path):
    import httpx2
    from huggingface_hub.errors import RepositoryNotFoundError

    def refuse(**kwargs):
        response = httpx2.Response(404, request=httpx2.Request("GET", "https://huggingface.co/api/models/me/models"))
        raise RepositoryNotFoundError("Repository Not Found", response=response)

    monkeypatch.setattr(hub, "snapshot_download", refuse)
    path = tmp_path / "c.yaml"
    path.write_text(yaml.safe_dump(cfg))
    monkeypatch.setattr("sys.argv", ["hub", "pull-run", "--config", str(path)])
    with pytest.raises(SystemExit, match="RepositoryNotFoundError"):
        hub.main()
