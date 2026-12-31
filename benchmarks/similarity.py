"""Stratify by the highest identity among long, significant nonself matches."""

import shutil
import subprocess

from benchmarks.cohort import ROOT


def strata(accessions, lines):
    best = {}
    hits = set()
    for line in lines:
        q, s, identity, qc, sc, evalue, _ = line.split()
        if q == s or float(evalue) > 0.001:
            continue
        hits.add(q)
        if min(float(qc), float(sc)) >= 70:
            best[q] = max(best.get(q, 0), float(identity))
    result = {}
    for q in accessions:
        if q in best:
            result[q] = ("remote" if best[q] < 30 else "close", best[q])
        else:
            result[q] = ("partial" if q in hits else "no_hit", "")
    return result


def search(fasta, output):
    binary = shutil.which("diamond") or str(ROOT / "diamond.exe")
    subprocess.run(  # noqa: S603
        [
            binary,
            "blastp",
            "-d",
            str(ROOT / "pool"),
            "-q",
            str(fasta),
            "--very-sensitive",
            "--threads",
            "3",
            "--max-target-seqs",
            "0",
            "--evalue",
            "0.001",
            "--outfmt",
            "6",
            "qseqid",
            "sseqid",
            "pident",
            "qcovhsp",
            "scovhsp",
            "evalue",
            "bitscore",
            "--out",
            str(output),
            "--quiet",
        ],
        check=True,
    )


if __name__ == "__main__":
    search(ROOT / "targets.fa", ROOT / "identity.tsv")
