"""Write experiment results and repair an interrupted append before resuming."""

from __future__ import annotations

import json
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import NotRequired, TypedDict


class ProgressEntry(TypedDict):
    method: str
    protein: str
    status: str
    n: int
    seconds: float
    channels: NotRequired[dict[str, str]]
    contexts: NotRequired[dict]


def write_json(path: Path, data: dict) -> None:
    """Replace a JSON manifest only after the new file has been written."""
    with NamedTemporaryFile(dir=path.parent, mode="w", encoding="utf-8", delete=False) as handle:
        temporary = Path(handle.name)
        json.dump(data, handle, sort_keys=True, indent=2)
        handle.write("\n")
    temporary.replace(path)


class RunArtifacts:
    """One writer per run. The progress journal marks complete method–protein pairs."""

    def __init__(self, root: Path, methods: list[str], identity: dict) -> None:
        self.root = root
        self.progress = root / "progress.jsonl"
        self.entries: list[ProgressEntry] = []
        self.completed: set[tuple[str, str]] = set()
        (root / "predictions").mkdir(parents=True, exist_ok=True)
        (root / "candidates").mkdir(exist_ok=True)
        identity_path = root / "run-identity.json"
        if identity_path.exists():
            if json.loads(identity_path.read_bytes()) != identity:
                raise ValueError("Run inputs changed. Choose a fresh output directory.")
            self._restore_progress()
            for method in methods:
                proteins = {protein for name, protein in self.completed if name == method}
                for directory in ("predictions", "candidates"):
                    self._discard_uncommitted(self._table(directory, method), proteins)
        elif self.progress.exists():
            raise ValueError(
                "Previous output lacks a run identity. Choose a fresh output directory."
            )
        else:
            write_json(identity_path, identity)

    def _restore_progress(self) -> None:
        if not self.progress.exists():
            return
        data = self.progress.read_bytes()
        if data and not data.endswith(b"\n"):
            # A complete record is written with its terminating newline.
            data = data[: data.rfind(b"\n") + 1]
            with self.progress.open("r+b") as handle:
                handle.truncate(len(data))
        self.entries = [json.loads(line) for line in data.splitlines()]
        self.completed = {(entry["method"], entry["protein"]) for entry in self.entries}

    def _table(self, directory: str, method: str) -> Path:
        if not method or Path(method).name != method or method in {".", ".."}:
            raise ValueError(f"Invalid method name for result files: {method!r}")
        return self.root / directory / f"{method}.tsv"

    @staticmethod
    def _discard_uncommitted(path: Path, completed: set[str]) -> None:
        if not path.is_file():
            return
        with (
            path.open(encoding="utf-8") as source,
            NamedTemporaryFile(dir=path.parent, mode="w", encoding="utf-8", delete=False) as output,
        ):
            dropped = False
            for line in source:
                if line.partition("\t")[0] in completed:
                    output.write(line)
                else:
                    dropped = True
        temporary = Path(output.name)
        if dropped:
            temporary.replace(path)
        else:
            temporary.unlink()

    def record(
        self,
        entry: ProgressEntry,
        scores: dict[str, float] | None,
        origins: dict[str, list[str]] | None,
    ) -> None:
        protein, method = entry["protein"], entry["method"]
        if origins is not None:
            with self._table("candidates", method).open("a", encoding="utf-8") as handle:
                for go_id, sources in sorted(origins.items()):
                    handle.write(f"{protein}\t{go_id}\t{','.join(sources)}\n")
        if scores is not None:
            with self._table("predictions", method).open("a", encoding="utf-8") as handle:
                for go_id in sorted(scores, key=lambda term: (-scores[term], term)):
                    handle.write(f"{protein}\t{go_id}\t{scores[go_id]:.6f}\n")
        with self.progress.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(entry) + "\n")
        self.entries.append(entry)
        self.completed.add((method, protein))
