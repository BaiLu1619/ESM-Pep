#!/usr/bin/env python3
"""Step 3 of ESM-Pep reproduction: continue-pretrain ESM-2 (650M) on peptides with MLM.

Hyper-parameters recovered from the released ESM-Pep checkpoint
(training_args.bin): lr 5e-5, per-device batch 64, linear schedule, no warmup,
weight decay 0, seed 42, fp32, evaluation every epoch, 100 epochs.
Checkpoints are limited to the latest epoch (each file is ~2.6 GB).
"""

import argparse
import os

import torch
from datasets import Dataset
from transformers import (AutoTokenizer, DataCollatorForLanguageModeling, EsmForMaskedLM,
                          Trainer, TrainingArguments, set_seed)

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "..", "data")
# Hugging Face id; set ESM2_PATH to a local snapshot if the weights are already on disk.
ESM2 = os.environ.get("ESM2_PATH", "facebook/esm2_t33_650M_UR50D")


def find_snapshot(root):
    snap = os.path.join(root, "snapshots")
    return os.path.join(snap, sorted(os.listdir(snap))[0]) if os.path.isdir(snap) else root


def load_lines(path):
    with open(path) as fh:
        return [l.strip() for l in fh if l.strip()]


def mlm_accuracy(eval_pred):
    preds, labels = eval_pred  # preds are already argmax-ed ids
    mask = labels != -100
    return {"accuracy": float((preds[mask] == labels[mask]).mean())}


def preprocess_logits(logits, labels):
    return logits.argmax(dim=-1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=float, default=10)
    ap.add_argument("--lr", type=float, default=5e-5)
    ap.add_argument("--bsz", type=int, default=64, help="per-device batch size")
    ap.add_argument("--max_len", type=int, default=52)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out", default=os.path.join(HERE, "..", "outputs"))
    args = ap.parse_args()

    set_seed(args.seed)
    torch.backends.cuda.matmul.allow_tf32 = True
    base = find_snapshot(ESM2) if os.path.isdir(ESM2) else ESM2
    tok = AutoTokenizer.from_pretrained(base)
    model = EsmForMaskedLM.from_pretrained(base)

    def encode(seqs):
        ds = Dataset.from_dict({"seq": seqs})
        return ds.map(lambda b: tok(b["seq"], truncation=True, max_length=args.max_len),
                      batched=True, remove_columns=["seq"])

    train_ds = encode(load_lines(os.path.join(DATA, "esmpep_train.txt")))
    val_ds = encode(load_lines(os.path.join(DATA, "esmpep_val.txt")))
    print(f"train {len(train_ds)}  val {len(val_ds)}", flush=True)

    collator = DataCollatorForLanguageModeling(tok, mlm=True, mlm_probability=0.15)
    targs = TrainingArguments(
        output_dir=args.out,
        num_train_epochs=args.epochs,
        learning_rate=args.lr,
        per_device_train_batch_size=args.bsz,
        per_device_eval_batch_size=args.bsz,
        weight_decay=0.0,
        warmup_steps=0,
        lr_scheduler_type="linear",
        evaluation_strategy="epoch",
        save_strategy="epoch",
        save_total_limit=1,
        logging_steps=50,
        seed=args.seed,
        fp16=False,
        bf16=False,
        dataloader_num_workers=4,
        report_to=[],
        remove_unused_columns=True,
    )
    trainer = Trainer(model=model, args=targs, train_dataset=train_ds, eval_dataset=val_ds,
                      data_collator=collator, compute_metrics=mlm_accuracy,
                      preprocess_logits_for_metrics=preprocess_logits)
    print("baseline eval (before training):", trainer.evaluate(), flush=True)
    trainer.train()
    final = os.path.join(args.out, "final")
    trainer.save_model(final)
    tok.save_pretrained(final)
    print("final eval:", trainer.evaluate(), flush=True)
    print("saved ->", final, flush=True)


if __name__ == "__main__":
    main()
