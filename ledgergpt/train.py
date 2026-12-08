import argparse
import csv
import math
import os
import time
from pathlib import Path

import numpy as np
import torch
from tqdm import tqdm

from .config import load_config, pick_device, set_seed
from .data import load_split
from .model import build_model
from .tokenizer import Tokenizer

IGNORE = -100  # F.cross_entropy skips targets with this value; used for PAD
LOG_FIELDS = ["step", "train_loss", "val_loss", "lr", "elapsed_s"]


def make_xy(tokens, pad_id, device):
    batch = torch.as_tensor(tokens, dtype=torch.long, device=device)
    x, y = batch[:, :-1], batch[:, 1:].clone()
    y[y == pad_id] = IGNORE
    return x, y


def loss_on_batch(model, tokens, pad_id, device):
    x, y = make_xy(tokens, pad_id, device)
    _, loss = model(x, y)
    return loss


@torch.no_grad()
def estimate_val_loss(model, val_tokens, tcfg, pad_id, device):
    rng = np.random.default_rng(tcfg["seed"] + 1)  # same batches at every evaluation
    model.eval()
    losses = []
    for _ in range(tcfg["eval_iters"]):
        idx = rng.integers(0, len(val_tokens), size=tcfg["batch_size"])
        losses.append(loss_on_batch(model, val_tokens[idx], pad_id, device).item())
    model.train()
    return float(np.mean(losses))


def save_checkpoint(path, step, model, optimizer, rng, cfg):
    state = {
        "step": step,
        "model": model.state_dict(),
        "optimizer": optimizer.state_dict(),
        "batch_rng": rng.bit_generator.state,
        "torch_rng": torch.get_rng_state(),
        "cuda_rng": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
        "config": cfg,
    }
    tmp = f"{path}.tmp"
    torch.save(state, tmp)
    os.replace(tmp, path)  # a run killed mid-save keeps the previous checkpoint


def load_checkpoint(path, model, optimizer, rng, device):
    state = torch.load(path, map_location=device, weights_only=True)
    model.load_state_dict(state["model"])
    optimizer.load_state_dict(state["optimizer"])
    rng.bit_generator.state = state["batch_rng"]
    torch.set_rng_state(state["torch_rng"].cpu())
    if state["cuda_rng"] is not None and torch.cuda.is_available():
        torch.cuda.set_rng_state_all([s.cpu() for s in state["cuda_rng"]])
    return state["step"]


def reset_log(path, keep_up_to=None):
    rows = []
    if keep_up_to is not None and path.exists():
        with open(path, newline="") as f:
            rows = [r for r in csv.DictReader(f) if int(r["step"]) <= keep_up_to]
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=LOG_FIELDS)
        writer.writeheader()
        writer.writerows(rows)


def append_log(path, row):
    with open(path, "a", newline="") as f:
        csv.DictWriter(f, fieldnames=LOG_FIELDS).writerow(row)


def lr_at(step, tcfg):
    # linear warmup, then cosine decay to min_lr; depends only on step, so resume is safe
    base, warm, total = tcfg["lr"], tcfg.get("warmup_steps", 0), tcfg["max_steps"]
    min_lr = tcfg.get("min_lr", base * 0.1)
    if step < warm:
        return base * step / warm
    progress = (step - warm) / max(1, total - warm)
    return min_lr + 0.5 * (base - min_lr) * (1 + math.cos(math.pi * progress))


def train(cfg, resume=True, stop_at=None):
    # stop_at ends this call early (a checkpoint is saved there) so a long run can be done in chunks
    dcfg, mcfg, tcfg = cfg["data"], cfg["model"], cfg["train"]
    if mcfg["block_size"] < dcfg["seq_len"] - 1:
        raise ValueError(f"model block_size {mcfg['block_size']} is smaller than the {dcfg['seq_len'] - 1} input characters per sequence")

    set_seed(tcfg["seed"])
    device = pick_device(tcfg.get("device", "auto"))
    tokenizer = Tokenizer()
    train_tokens, _ = load_split(dcfg["out_dir"], "train", dcfg["seq_len"])
    val_tokens, _ = load_split(dcfg["out_dir"], "val", dcfg["seq_len"])

    model = build_model(mcfg, tokenizer.vocab_size).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=tcfg["lr"], weight_decay=tcfg.get("weight_decay", 0.0))
    run_dir = Path(tcfg["out_dir"])
    run_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path, log_path = run_dir / "ckpt.pt", run_dir / "log.csv"
    rng = np.random.default_rng(tcfg["seed"])  # picks the training batches; its state is checkpointed

    step = 0
    if resume and ckpt_path.exists():
        step = load_checkpoint(ckpt_path, model, optimizer, rng, device)
        reset_log(log_path, keep_up_to=step)  # drop rows logged after the checkpoint
        print(f"resumed from step {step}")
    else:
        reset_log(log_path)

    end = tcfg["max_steps"] if stop_at is None else min(stop_at, tcfg["max_steps"])
    start = time.time()
    model.train()
    for step in tqdm(range(step + 1, end + 1), initial=step, total=end, desc="train"):
        idx = rng.integers(0, len(train_tokens), size=tcfg["batch_size"])
        loss = loss_on_batch(model, train_tokens[idx], tokenizer.pad_id, device)
        if not torch.isfinite(loss):
            raise RuntimeError(f"loss is {loss.item()} at step {step}")
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        if tcfg.get("grad_clip"):
            torch.nn.utils.clip_grad_norm_(model.parameters(), tcfg["grad_clip"])
        for group in optimizer.param_groups:
            group["lr"] = lr_at(step, tcfg)
        optimizer.step()

        val = estimate_val_loss(model, val_tokens, tcfg, tokenizer.pad_id, device) if step % tcfg["eval_interval"] == 0 else ""
        if step % tcfg["log_interval"] == 0 or val != "":
            append_log(log_path, {"step": step, "train_loss": loss.item(), "val_loss": val,
                                  "lr": optimizer.param_groups[0]["lr"], "elapsed_s": round(time.time() - start, 1)})
        if step % tcfg["ckpt_interval"] == 0 or step == end:
            save_checkpoint(ckpt_path, step, model, optimizer, rng, cfg)
    return model


def main():
    p = argparse.ArgumentParser(description="Train a model on the ledger data for a config")
    p.add_argument("--config", required=True)
    p.add_argument("--no-resume", action="store_true", help="start from step 0 even if a checkpoint exists")
    p.add_argument("--stop-at", type=int, help="stop after this step (resume later to continue)")
    args = p.parse_args()
    try:
        train(load_config(args.config), resume=not args.no_resume, stop_at=args.stop_at)
    except NotImplementedError as e:
        raise SystemExit(f"cannot train yet: {e}")


if __name__ == "__main__":
    main()
