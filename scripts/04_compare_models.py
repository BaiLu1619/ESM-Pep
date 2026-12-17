#!/usr/bin/env python3
"""Step 4 of ESM-Pep reproduction: compare MLM quality on the held-out peptide set.

Compares, with the *same fixed masks*:
  - base ESM-2 650M
  - the released ESM-Pep checkpoint
  - our small-scale ESM-Pep (outputs/final)

A successful reproduction should show: ours > base, and official >= ours (the official
model saw ~10x more data and 10x more epochs).
"""

import os
import sys

import torch
from transformers import AutoTokenizer, DataCollatorForLanguageModeling, EsmForMaskedLM

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "..", "data")


def snapshot(root):
    snap = os.path.join(root, "snapshots")
    return os.path.join(snap, sorted(os.listdir(snap))[0]) if os.path.isdir(snap) else root


def resolve(path):
    return snapshot(path) if os.path.isdir(path) else path


MODELS = {
    "ESM-2 (base)": resolve(os.environ.get("ESM2_PATH", "facebook/esm2_t33_650M_UR50D")),
    "ESM-Pep (official)": resolve(os.environ["ESMPEP_OFFICIAL"]) if os.environ.get("ESMPEP_OFFICIAL") else "",
    "ESM-Pep (ours)": os.path.join(HERE, "..", "outputs", "final"),
}


@torch.no_grad()
def evaluate(path, seqs, n_rounds=5, bsz=64, seed=0):
    tok = AutoTokenizer.from_pretrained(path)
    model = EsmForMaskedLM.from_pretrained(path).cuda().eval()
    coll = DataCollatorForLanguageModeling(tok, mlm=True, mlm_probability=0.15)
    correct = total = 0
    loss_sum = 0.0
    for r in range(n_rounds):
        torch.manual_seed(seed + r)  # identical masks for every model
        for i in range(0, len(seqs), bsz):
            enc = [tok(s, truncation=True, max_length=52) for s in seqs[i:i + bsz]]
            batch = coll(enc)
            batch = {k: v.cuda() for k, v in batch.items()}
            logits = model(input_ids=batch["input_ids"],
                           attention_mask=batch["attention_mask"]).logits
            labels = batch["labels"]
            m = labels != -100
            correct += (logits.argmax(-1)[m] == labels[m]).sum().item()
            loss_sum += torch.nn.functional.cross_entropy(logits[m], labels[m], reduction="sum").item()
            total += m.sum().item()
    del model
    torch.cuda.empty_cache()
    return correct / total, loss_sum / total, total


def main():
    seqs = [l.strip() for l in open(os.path.join(DATA, "esmpep_val.txt")) if l.strip()]
    print(f"held-out peptides: {len(seqs)}")
    print(f"{'model':22s} {'masked acc':>11s} {'masked loss':>12s} {'#tokens':>9s}")
    for name, path in MODELS.items():
        local = path.startswith(("/", ".")) or os.path.isdir(path)
        if not path or (local and not os.path.exists(path)):
            print(f"{name:22s}   (missing)")
            continue
        acc, loss, n = evaluate(path, seqs)
        print(f"{name:22s} {acc:11.4f} {loss:12.4f} {n:9d}", flush=True)


if __name__ == "__main__":
    sys.exit(main())
