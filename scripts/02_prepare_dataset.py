#!/usr/bin/env python3
"""Step 2 of ESM-Pep reproduction: clean, de-duplicate, cluster and split the peptides.

- keep only the 20 standard amino acids, length 2-50, upper-cased (D-amino acids -> L)
- exact de-duplication
- MMseqs2 clustering, then split *by cluster* so near-identical peptides never straddle
  train / validation (the paper's output dir is named "output_clust")

Outputs (../data/):  esmpep_train.txt, esmpep_val.txt  (one sequence per line)
"""

import argparse
import collections
import os
import random
import re
import shutil
import subprocess

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.abspath(os.path.join(HERE, "..", "data"))
STD = set("ACDEFGHIKLMNPQRSTVWY")


def clean(path, min_len, max_len):
    seen, rows = set(), []
    counts = collections.Counter()
    with open(path) as fh:
        for line in fh:
            src, ident, seq = line.rstrip("\n").split("\t")
            seq = re.sub(r"[^A-Za-z]", "", seq).upper()
            counts["raw_" + src] += 1
            if not (min_len <= len(seq) <= max_len) or set(seq) - STD:
                counts["drop_invalid"] += 1
                continue
            if seq in seen:
                counts["drop_duplicate"] += 1
                continue
            seen.add(seq)
            rows.append((src, ident, seq))
            counts["kept_" + src] += 1
    print(dict(counts))
    return rows


def cluster(rows, min_id, cov, workdir):
    shutil.rmtree(workdir, ignore_errors=True)
    os.makedirs(workdir)
    fasta = os.path.join(workdir, "pep.fasta")
    with open(fasta, "w") as fh:
        for i, (_, _, seq) in enumerate(rows):
            fh.write(f">p{i}\n{seq}\n")
    prefix = os.path.join(workdir, "clu")
    cmd = [
        "mmseqs", "easy-cluster", fasta, prefix,
        os.path.join(workdir, "tmp"), "--min-seq-id", str(min_id), "-c", str(cov),
        "--cov-mode", "1", "-s", "7.5", "--threads", "32", "-v", "1",
    ]
    subprocess.run(cmd, check=True)
    members = collections.defaultdict(list)
    with open(prefix + "_cluster.tsv") as fh:
        for line in fh:
            rep, mem = line.split()
            members[rep].append(int(mem[1:]))
    return list(members.values())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--min_len", type=int, default=2)
    ap.add_argument("--max_len", type=int, default=50)
    ap.add_argument("--min_id", type=float, default=0.5)
    ap.add_argument("--cov", type=float, default=0.8)
    ap.add_argument("--val_frac", type=float, default=0.05)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    rows = clean(os.path.join(DATA, "peptides_raw.tsv"), args.min_len, args.max_len)
    clusters = cluster(rows, args.min_id, args.cov, os.path.join(DATA, "mmseqs_esmpep"))
    print(f"{len(rows)} peptides -> {len(clusters)} clusters "
          f"(largest {max(map(len, clusters))})")

    rng = random.Random(args.seed)
    rng.shuffle(clusters)
    n_val_target = int(len(rows) * args.val_frac)
    val_idx, train_idx = [], []
    for members in clusters:
        (val_idx if len(val_idx) < n_val_target else train_idx).extend(members)

    for name, idx in (("train", train_idx), ("val", val_idx)):
        out = os.path.join(DATA, f"esmpep_{name}.txt")
        with open(out, "w") as fh:
            for i in idx:
                fh.write(rows[i][2] + "\n")
        lens = [len(rows[i][2]) for i in idx]
        print(f"{name}: {len(idx)} sequences, mean len {sum(lens) / len(lens):.1f} -> {out}")


if __name__ == "__main__":
    main()
