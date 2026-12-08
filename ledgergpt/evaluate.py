import argparse

import numpy as np
import torch

from .config import load_config, pick_device
from .data import load_split
from .model import build_model
from .tokenizer import Tokenizer


@torch.no_grad()
def marker_accuracy(model, tokens, labels, tokenizer, device="cpu", batch_size=128, restrict_to_markers=True):
    """Accuracy of the '+'/'x' marker, teacher-forced, reported separately for valid and invalid transfers.

    The marker at character m is predicted from the logits at position m - 1. With
    restrict_to_markers the model chooses between '+' and 'x' only (chance is 50%); without it the
    prediction is the argmax over the whole vocabulary.
    """
    model.eval()
    plus, cross = tokenizer.stoi["+"], tokenizer.stoi["x"]
    right = {True: 0, False: 0}
    total = {True: 0, False: 0}
    for start in range(0, len(tokens), batch_size):
        sl = slice(start, start + batch_size)
        batch = torch.as_tensor(tokens[sl], dtype=torch.long, device=device)
        logits, _ = model(batch[:, :-1])  # logits[:, t] predicts batch[:, t + 1]
        if restrict_to_markers:
            pred = torch.where(logits[..., plus] >= logits[..., cross], plus, cross)
        else:
            pred = logits.argmax(-1)
        pred, batch = pred.cpu().numpy(), batch.cpu().numpy()

        valid = labels["valid"][sl]
        rows, cols = np.nonzero(valid >= 0)  # real transfers only; padding is -1
        marker = labels["marker_idx"][sl][rows, cols].astype(int)
        hit = pred[rows, marker - 1] == batch[rows, marker]
        is_valid = valid[rows, cols] == 1
        for kind in (True, False):
            right[kind] += int(hit[is_valid == kind].sum())
            total[kind] += int((is_valid == kind).sum())

    def acc(kind):
        return right[kind] / total[kind] if total[kind] else float("nan")

    n = total[True] + total[False]
    return {
        "valid_acc": acc(True),
        "invalid_acc": acc(False),
        "overall_acc": (right[True] + right[False]) / n if n else float("nan"),
        "n_valid": total[True],
        "n_invalid": total[False],
    }


def evaluate_checkpoint(cfg, ckpt_path, split="test", batch_size=128):
    dcfg = cfg["data"]
    device = pick_device(cfg["train"].get("device", "auto"))
    tokenizer = Tokenizer()
    tokens, labels = load_split(dcfg["out_dir"], split, dcfg["seq_len"])
    model = build_model(cfg["model"], tokenizer.vocab_size).to(device)
    state = torch.load(ckpt_path, map_location=device, weights_only=True)
    model.load_state_dict(state["model"])
    return marker_accuracy(model, tokens, labels, tokenizer, device, batch_size)


def main():
    p = argparse.ArgumentParser(description="Marker accuracy of a checkpoint on a split")
    p.add_argument("--config", required=True)
    p.add_argument("--ckpt", required=True)
    p.add_argument("--split", default="test")
    args = p.parse_args()
    try:
        r = evaluate_checkpoint(load_config(args.config), args.ckpt, args.split)
    except NotImplementedError as e:
        raise SystemExit(f"cannot evaluate yet: {e}")
    print(f"{args.split}: valid transfers   {r['valid_acc']:.4f}  (n={r['n_valid']})")
    print(f"{args.split}: invalid transfers {r['invalid_acc']:.4f}  (n={r['n_invalid']})")
    print(f"{args.split}: overall           {r['overall_acc']:.4f}")


if __name__ == "__main__":
    main()
