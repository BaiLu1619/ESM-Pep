#!/usr/bin/env python3
"""Step 1 of ESM-Pep reproduction: collect raw peptide sequences from public databases.

Sources (small-scale subset of what the paper used):
  - APD3      (antimicrobial peptide database, fasta release)
  - DBAASP    (REST API, paginated)
  - UniProt   (reviewed entries with length 2-50; a stand-in for the paper's PeptideAtlas /
               SATPDB, which are either huge or unreachable from here)

Output: ../data/peptides_raw.tsv  (source <TAB> id <TAB> sequence)
This module is self-contained under repro/prediction and does not import the other modules.
"""

import json
import os
import re
import sys
import time

import requests

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.abspath(os.path.join(HERE, "..", "data"))
os.makedirs(DATA, exist_ok=True)

STD = set("ACDEFGHIKLMNPQRSTVWY")
SESSION = requests.Session()
SESSION.trust_env = False  # mirrors/databases are reachable directly; skip the slow tunnel


def get(url, **kw):
    for attempt in range(6):
        try:
            r = SESSION.get(url, timeout=60, **kw)
            r.raise_for_status()
            return r
        except Exception as exc:  # noqa: BLE001
            print(f"  retry {attempt + 1} for {url[:80]}: {exc}", flush=True)
            time.sleep(3 * (attempt + 1))
    raise RuntimeError(f"failed: {url}")


def collect_apd():
    url = "https://aps.unmc.edu/assets/sequences/APD_sequence_release_09142020.fasta"
    text = get(url).text
    rows, ident, seq = [], None, []
    for line in text.splitlines():
        if line.startswith(">"):
            if ident is not None:
                rows.append(("APD", ident, "".join(seq)))
            ident, seq = line[1:].split("|")[0], []
        else:
            seq.append(line.strip())
    if ident is not None:
        rows.append(("APD", ident, "".join(seq)))
    print(f"APD: {len(rows)} entries", flush=True)
    return rows


def collect_dbaasp(page=500):
    rows, offset, total = [], 0, None
    while True:
        r = get("https://dbaasp.org/peptides", params={"limit": page, "offset": offset},
                headers={"Accept": "application/json"})
        js = r.json()
        data = js.get("data", [])
        if total is None:
            total = js.get("totalCount") or js.get("total") or js.get("count")
            print(f"DBAASP: reported total = {total}", flush=True)
        if not data:
            break
        for p in data:
            # only single-chain ("monomer") peptides map cleanly to one sequence;
            # lowercase letters mark D-amino acids and are upper-cased downstream
            if p.get("complexity") == "monomer" and p.get("sequence"):
                rows.append(("DBAASP", str(p.get("dbaaspId") or p.get("id")), p["sequence"]))
        offset += page
        print(f"  DBAASP offset {offset}, kept {len(rows)}", flush=True)
        if total and offset >= int(total):
            break
        if len(data) < page:
            break
    print(f"DBAASP: {len(rows)} single-chain entries", flush=True)
    return rows


def collect_uniprot(max_len=50, limit=None):
    url = "https://rest.uniprot.org/uniprotkb/stream"
    params = {"query": f"reviewed:true AND length:[2 TO {max_len}]", "format": "fasta"}
    text = get(url, params=params).text
    rows, ident, seq = [], None, []
    for line in text.splitlines():
        if line.startswith(">"):
            if ident is not None:
                rows.append(("UniProt", ident, "".join(seq)))
            ident, seq = line[1:].split()[0].split("|")[1], []
        else:
            seq.append(line.strip())
    if ident is not None:
        rows.append(("UniProt", ident, "".join(seq)))
    if limit:
        rows = rows[:limit]
    print(f"UniProt: {len(rows)} entries", flush=True)
    return rows


def main():
    rows = []
    for fn in (collect_apd, collect_dbaasp, collect_uniprot):
        try:
            rows.extend(fn())
        except Exception as exc:  # noqa: BLE001
            print(f"!! {fn.__name__} failed: {exc}", file=sys.stderr, flush=True)

    out = os.path.join(DATA, "peptides_raw.tsv")
    with open(out, "w") as fh:
        for src, ident, seq in rows:
            seq = re.sub(r"\s+", "", seq).upper()
            fh.write(f"{src}\t{ident}\t{seq}\n")
    print(f"wrote {len(rows)} rows -> {out}", flush=True)


if __name__ == "__main__":
    main()
