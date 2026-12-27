"""Score saved submissions with the pinned CAFA5 partial-knowledge evaluator."""

import argparse
import hashlib
import json
import shutil
import subprocess
import sys
import tarfile
from pathlib import Path

from protloom.ontology import Aspect
from research.cafa5 import ARCHIVE, OUTPUT, ROOT, SIZE, config

EXTERNAL = {
    "blast_CAFA5.tsv": "blast",
    "prott5_cosine_5.tsv": "prott5_5",
    "all_evidence.tsv": "all_evidence",
}
BASELINES = ROOT / "baselines.tar.gz"


def check_file(path: Path, expected: str) -> None:
    with path.open("rb") as handle:
        actual = hashlib.file_digest(handle, "md5").hexdigest()
    if actual != expected:
        raise ValueError(f"Published checksum mismatch: {path}")


def extract_baselines(
    targets: set[bytes] | None = None, folder: Path = OUTPUT / "external"
) -> None:
    check_file(BASELINES, "c6358483eefccae7b142bee0ee0bd8f0")
    if targets is None:
        targets = {
            p.encode() for aspect in Aspect for p in config(aspect).targets.read_text().split()
        }
    folder.mkdir(exist_ok=True, parents=True)
    found = set()
    with tarfile.open(BASELINES, "r:gz") as archive:
        for item in archive:
            method = EXTERNAL.get(Path(item.name).name)
            if not method:
                continue
            print(item.name, flush=True)
            source = archive.extractfile(item)
            assert source is not None
            with (folder / f"{method}.tsv").open("wb") as dest:
                for row in source:
                    if row.partition(b"\t")[0] in targets:
                        dest.write(row)
            found.add(method)
            if found == set(EXTERNAL.values()):
                return
    raise ValueError(f"Missing baselines: {set(EXTERNAL.values()) - found}")


def component_scores(folder: Path, aspect: Aspect) -> None:
    """Export the recorded TabICL component of each production call without refitting."""
    entries = [json.loads(line) for line in (folder / "progress.jsonl").read_text().splitlines()]
    path = folder / "predictions/tabicl.tsv"
    with path.open("w", encoding="ascii") as out:
        for entry in entries:
            if entry["method"] != "adaptive":
                continue
            if entry["status"] != "ok":
                raise ValueError("Missing production prediction")
            scores = entry["contexts"][aspect.value]["tabicl"]
            for term, score in sorted(scores.items()):
                out.write(f"{entry['protein']}\t{term}\t{score:.6f}\n")


def score(aspect: Aspect, external: bool) -> None:
    cfg = config(aspect)
    folder = OUTPUT / aspect.value
    group = "external" if external else "internal"
    source = OUTPUT / "external" if external else folder / "predictions"
    if not external and not (folder / "run.json").exists():
        raise ValueError("Incomplete prediction run")
    if not external:
        component_scores(folder, aspect)
    methods = list(EXTERNAL.values()) if external else [*cfg.methods, "tabicl"]
    if {f.stem for f in source.iterdir()} != set(methods):
        raise ValueError("Unexpected submission files")
    if len(set(cfg.targets.read_text().split())) != SIZE:
        raise ValueError("Target count mismatch")
    toi = folder / "toi.tsv"
    folder.mkdir(exist_ok=True, parents=True)
    check_file(ARCHIVE, "9c205cb107c638a1188203fef4026bd4")
    with tarfile.open(ARCHIVE) as archive, toi.open("wb") as dst:
        handle = archive.extractfile("full_evaluation/toi_2025_03.tsv")
        assert handle is not None
        shutil.copyfileobj(handle, dst)
    subprocess.run(  # noqa: S603
        [
            sys.executable,
            "-m",
            "cafaeval",
            str(ROOT / "go-basic.obo"),
            str(source),
            str(cfg.ground_truth),
            "-known",
            str(cfg.known),
            "-ia",
            str(cfg.information_accretion),
            "-toi",
            str(toi),
            "-prop",
            "fill",
            "-th_step",
            "0.001",
            "-no_orphans",
            "-threads",
            "1",
            "-out_dir",
            str(folder / group),
        ],
        check=True,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["extract", "internal", "external"])
    parser.add_argument("--aspect", choices=[a.value for a in Aspect])
    args = parser.parse_args()
    if args.stage == "extract":
        extract_baselines()
    else:
        for aspect in [Aspect(args.aspect)] if args.aspect else Aspect:
            score(aspect, args.stage == "external")
