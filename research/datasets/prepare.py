"""Derive a controlled temporal benchmark (targets/known/ground truth) from a later GAF.

    uv run python -m research.datasets.prepare --gaf LATER.gaf.gz --snapshot SNAPSHOT_DIR \
        --cutoff 2023-01-01 --end 2024-06-30 --out data/benchmarks/temporal
"""

from __future__ import annotations

import argparse
from pathlib import Path

from protloom.ontology import Ontology
from research.datasets.benchmark import make_temporal_benchmark


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        prog="research.datasets.prepare",
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--gaf", type=Path, required=True)
    parser.add_argument("--snapshot", type=Path, required=True)
    parser.add_argument("--cutoff", required=True)
    parser.add_argument("--end", required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)
    ontology = Ontology.from_obo(args.snapshot / "go-basic.obo")
    bench = make_temporal_benchmark(args.gaf, ontology, args.cutoff, args.end, args.out)
    print(
        f"{len(bench.targets)} targets, {sum(map(len, bench.ground_truth.values()))} "
        f"future annotations written to {args.out}"
    )


if __name__ == "__main__":
    main()
