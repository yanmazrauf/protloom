"""Extract only the frozen targets from public CAFA5 prediction archives."""

import json
from collections import defaultdict
from zipfile import ZipFile

from benchmarks.ablation.cohort import TAXA
from benchmarks.cafa5.score import extract_baselines
from benchmarks.comparison.predict import ROOT, test_cases
from protloom.data.snapshots import sha256_file

ARCHIVES = {
    "sprof": "c7596473003bb4ac823f0e39ae5b6009b513bee77b7532203f09cf8641b4d3c7",
    "inga": "7ebd642c6cc9b3f0ea7321680ae1fb1f20085053b02b57583f4af5c204b0dfb9",
    "esm": "34054f8a2562071755aa60b434a75a4ad69cc43a7a3036c151e0f1a34cf87b3e",
}


def extract(archive, method, targets):
    rows = defaultdict(dict)
    delimiter = b"," if method == "inga" else b"\t"
    for name in archive.namelist():
        if method == "inga" and int(name.split("_")[0]) not in TAXA:
            continue
        with archive.open(name) as stream:
            for line in stream:
                accession, _, pair = line.partition(delimiter)
                if accession not in targets:
                    continue
                term, raw = pair.split(delimiter)
                value = float(raw)
                if not 0 <= value <= 1:
                    raise ValueError(f"Invalid {method} score")
                terms = rows[accession.decode()]
                t = term.decode()
                terms[t] = max(terms.get(t, 0.0), value)
    return rows


def main():
    targets = {c["accession"].encode() for c in test_cases()}
    extract_baselines(targets, ROOT)
    for method, digest in ARCHIVES.items():
        path = ROOT / f"{method}.download"
        if sha256_file(path) != digest:
            raise ValueError(f"Unexpected archive {method}")
        with ZipFile(path) as archive:
            rows = extract(archive, method, targets)
        print(method, len(rows), sum(map(len, rows.values())), flush=True)
        (ROOT / f"{method}.json").write_text(json.dumps(rows, sort_keys=True))


if __name__ == "__main__":
    main()
