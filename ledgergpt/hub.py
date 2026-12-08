"""Move data and training runs between this machine and Hugging Face.

Data goes to a dataset repo, runs (checkpoint, log, config) go to a model repo, one folder per
dataset or run. The token comes from the HF_TOKEN environment variable (huggingface_hub reads it
itself), and the repo ids come from the `hub:` section of the config.

    python -m ledgergpt.hub push-data --config configs/s1m.yaml
    python -m ledgergpt.hub pull-data --config configs/s1m.yaml
    python -m ledgergpt.hub push-run  --config configs/s1m.yaml
    python -m ledgergpt.hub pull-run  --config configs/s1m.yaml    # then train.py resumes from it
"""
import argparse
from pathlib import Path

import yaml
from huggingface_hub import HfApi, snapshot_download
from huggingface_hub.errors import HfHubHTTPError, LocalTokenNotFoundError

from .config import load_config

DATA_FILES = ["*.bin", "*.npz", "meta.json"]
RUN_FILES = ["ckpt.pt", "log.csv", "config.yaml"]


def _repo_id(cfg, key):
    repo = (cfg.get("hub") or {}).get(key)
    if not repo:
        raise ValueError(f"set hub.{key} in the config to a Hugging Face repo id such as 'your-username/name'")
    return repo


def _create(api, cfg, repo_id, repo_type):
    api.create_repo(repo_id=repo_id, repo_type=repo_type, exist_ok=True, private=(cfg.get("hub") or {}).get("private", True))


def push_data(cfg, token=None):
    repo_id, folder = _repo_id(cfg, "data_repo"), Path(cfg["data"]["out_dir"])
    api = HfApi(token=token)
    _create(api, cfg, repo_id, "dataset")
    api.upload_folder(repo_id=repo_id, repo_type="dataset", folder_path=str(folder), path_in_repo=folder.name,
                      allow_patterns=DATA_FILES, commit_message=f"data: {folder.name}")
    return repo_id, folder.name


def pull_data(cfg, token=None):
    repo_id, folder = _repo_id(cfg, "data_repo"), Path(cfg["data"]["out_dir"])
    folder.parent.mkdir(parents=True, exist_ok=True)
    snapshot_download(repo_id=repo_id, repo_type="dataset", local_dir=str(folder.parent),
                      allow_patterns=[f"{folder.name}/{p}" for p in DATA_FILES], token=token)
    return folder


def push_run(cfg, token=None):
    repo_id, folder = _repo_id(cfg, "model_repo"), Path(cfg["train"]["out_dir"])
    (folder / "config.yaml").write_text(yaml.safe_dump(cfg))  # which settings produced this checkpoint
    api = HfApi(token=token)
    _create(api, cfg, repo_id, "model")
    api.upload_folder(repo_id=repo_id, repo_type="model", folder_path=str(folder), path_in_repo=folder.name,
                      allow_patterns=RUN_FILES, commit_message=f"run: {folder.name}")
    return repo_id, folder.name


def pull_run(cfg, token=None):
    repo_id, folder = _repo_id(cfg, "model_repo"), Path(cfg["train"]["out_dir"])
    folder.parent.mkdir(parents=True, exist_ok=True)
    snapshot_download(repo_id=repo_id, repo_type="model", local_dir=str(folder.parent),
                      allow_patterns=[f"{folder.name}/{p}" for p in RUN_FILES], token=token)
    return folder


COMMANDS = {"push-data": push_data, "pull-data": pull_data, "push-run": push_run, "pull-run": pull_run}


def main():
    p = argparse.ArgumentParser(description="Sync data and runs with Hugging Face")
    p.add_argument("command", choices=COMMANDS)
    p.add_argument("--config", required=True)
    args = p.parse_args()
    try:
        result = COMMANDS[args.command](load_config(args.config))
    except (ValueError, FileNotFoundError) as e:
        raise SystemExit(f"{args.command}: {e}")
    except HfHubHTTPError as e:  # for example the repo does not exist yet, or the token may not read it
        raise SystemExit(f"{args.command}: Hugging Face refused the request ({type(e).__name__}): {e}")
    except LocalTokenNotFoundError:
        raise SystemExit(f"{args.command}: no Hugging Face token found; set the HF_TOKEN environment variable")
    print(f"{args.command}: done ({result})")


if __name__ == "__main__":
    main()
