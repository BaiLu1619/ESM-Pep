#!/usr/bin/env python3
"""Build the ESM-Pep split from the four local corpora used by the released model.

Reads ../data/corpora/{peptideatlas,apd,dbaasp,satpdb}, keeps standard amino acids
of length 2-50, exact-deduplicates, clusters with MMseqs2, then splits by cluster.
After clustering, clusters are drawn until the released set sizes are filled:
272064 train sequences (4251 steps/epoch at batch size 64) and 71292 validation sequences.
"""

import argparse
import collections
import csv
import os
import random
import re
import shutil
import subprocess

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.abspath(os.path.join(HERE, "..", "data"))
CORPUS = os.path.join(DATA, "corpora")
STD = set("ACDEFGHIKLMNPQRSTVWY")


def fasta_seqs(path):
    seq = []
    with open(path) as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            if line.startswith(">"):
                if seq:
                    yield "".join(seq)
                    seq = []
            else:
                seq.append(line)
        if seq:
            yield "".join(seq)


def normalize(raw):
    return re.sub(r"[^A-Za-z]", "", raw).upper()


def accept(seq, min_len, max_len):
    return min_len <= len(seq) <= max_len and not (set(seq) - STD)


def collect(min_len, max_len):
    seen = set()
    rows = []
    counts = collections.Counter()

    def add(src, raw):
        counts["raw_" + src] += 1
        seq = normalize(raw)
        if not accept(seq, min_len, max_len):
            counts["drop_invalid_" + src] += 1
            return
        counts["kept_" + src] += 1
        if seq in seen:
            counts["drop_duplicate"] += 1
            return
        seen.add(seq)
        rows.append(seq)

    pa = os.path.join(CORPUS, "peptideatlas")
    for name in sorted(os.listdir(pa)):
        if name.endswith(".fasta"):
            for raw in fasta_seqs(os.path.join(pa, name)):
                add("peptideatlas", raw)
    for raw in fasta_seqs(os.path.join(CORPUS, "apd", "APD_sequence_release_09142020.fasta")):
        add("apd", raw)
    with open(os.path.join(CORPUS, "dbaasp", "DBAASP_monomer.tsv"), newline="") as fh:
        for rec in csv.DictReader(fh, delimiter="\t"):
            add("dbaasp", rec["sequence"])
    sat = os.path.join(CORPUS, "satpdb")
    for name in sorted(os.listdir(sat)):
        if name.endswith(".fasta"):
            for raw in fasta_seqs(os.path.join(sat, name)):
                add("satpdb", raw)
    print(dict(counts), flush=True)
    return rows


def cluster(rows, min_id, cov, workdir):
    shutil.rmtree(workdir, ignore_errors=True)
    os.makedirs(workdir)
    fasta = os.path.join(workdir, "pep.fasta")
    with open(fasta, "w") as fh:
        for i, seq in enumerate(rows):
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


def write_split(rows, clusters, val_target, train_target, seed):
    rng = random.Random(seed)
    rng.shuffle(clusters)
    val_idx, train_idx = [], []
    if train_target is None:
        n_val = int(round(len(rows) * val_target))
        for members in clusters:
            (val_idx if len(val_idx) < n_val else train_idx).extend(members)
    else:
        for members in clusters:
            if len(val_idx) < val_target:
                val_idx.extend(members)
            elif len(train_idx) < train_target:
                train_idx.extend(members)
            else:
                break
    for name, idx in (("train", train_idx), ("val", val_idx)):
        out = os.path.join(DATA, f"esmpep_{name}.txt")
        with open(out, "w") as fh:
            for i in idx:
                fh.write(rows[i] + "\n")
        mean = sum(len(rows[i]) for i in idx) / len(idx)
        print(f"{name}: {len(idx)} sequences, mean len {mean:.1f} -> {out}", flush=True)


def load_fasta_index(path):
    rows = []
    with open(path) as fh:
        seq = []
        for line in fh:
            line = line.strip()
            if line.startswith(">"):
                if seq:
                    rows.append("".join(seq))
                    seq = []
            elif line:
                seq.append(line)
        if seq:
            rows.append("".join(seq))
    return rows


def load_clusters(path):
    members = collections.defaultdict(list)
    with open(path) as fh:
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
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--train_target", type=int, default=272064)
    ap.add_argument("--val_target", type=int, default=71292)
    ap.add_argument("--from-cluster", action="store_true",
                    help="reuse ../data/mmseqs_esmpep from a finished clustering run")
    args = ap.parse_args()

    workdir = os.path.join(DATA, "mmseqs_esmpep")
    if args.from_cluster:
        rows = load_fasta_index(os.path.join(workdir, "pep.fasta"))
        clusters = load_clusters(os.path.join(workdir, "clu_cluster.tsv"))
        print(f"reused {len(rows)} peptides, {len(clusters)} clusters", flush=True)
    else:
        rows = collect(args.min_len, args.max_len)
        print(f"unique {len(rows)}", flush=True)
        clusters = cluster(rows, args.min_id, args.cov, workdir)
        print(f"{len(rows)} peptides -> {len(clusters)} clusters "
              f"(largest {max(map(len, clusters))})", flush=True)
    write_split(rows, clusters, args.val_target, args.train_target, args.seed)


if __name__ == "__main__":
    main()
