"""Frozen TabICLv2 adapter and GO-consistent score processing.

``fit`` conditions the pretrained transformer on the selected context; it does not update
foundation-model weights. Scores are uncalibrated *model scores* for ranking, not
probabilities of biological truth (context sampling changes the class prevalence).
"""

from __future__ import annotations

import hashlib
import logging
from collections.abc import Callable, Mapping
from pathlib import Path

import numpy as np

from protloom.ontology import Ontology

log = logging.getLogger(__name__)

#: ``scorer(X_context, y_context, X_query) -> positive-class scores``
Scorer = Callable[[np.ndarray, np.ndarray, np.ndarray], np.ndarray]


class ModelUnavailableError(RuntimeError):
    """The real model cannot be loaded or run; never replaced by a fallback scorer."""


class TabICLScorer:
    """Official ``tabicl.TabICLClassifier`` with a pinned local checkpoint.

    A new estimator is created per call (no mutable estimator state shared across
    requests); the checkpoint is read from local storage only, never downloaded here.
    """

    def __init__(
        self,
        checkpoint: Path,
        *,
        n_estimators: int = 8,
        batch_size: int = 8,
        device: str | None = None,
        seed: int = 0,
        expected_sha256: str | None = None,
    ) -> None:
        if not checkpoint.is_file():
            raise ModelUnavailableError(f"TabICL checkpoint not found: {checkpoint.name}")
        try:
            import tabicl  # noqa: F401
        except ImportError as exc:
            raise ModelUnavailableError(
                "tabicl is not installed (install the 'model' extra)"
            ) from exc
        self.checkpoint = checkpoint
        self.sha256 = _sha256(checkpoint)
        if expected_sha256 and self.sha256 != expected_sha256:
            raise ModelUnavailableError("TabICL checkpoint digest does not match the pinned value")
        self.n_estimators = n_estimators
        self.batch_size = batch_size
        self.device = device
        self.seed = seed

    @property
    def identity(self) -> str:
        return f"TabICLClassifier:{self.checkpoint.name}@sha256:{self.sha256[:12]}"

    def __call__(
        self, x_context: np.ndarray, y_context: np.ndarray, x_query: np.ndarray
    ) -> np.ndarray:
        from tabicl import TabICLClassifier

        classes = set(np.unique(y_context).tolist())
        if classes != {0, 1}:
            raise ValueError("Context must contain both classes")
        clf = TabICLClassifier(
            n_estimators=self.n_estimators,
            batch_size=self.batch_size,
            model_path=self.checkpoint,
            allow_auto_download=False,
            device=self.device,
            random_state=self.seed,
            verbose=False,
        )
        try:
            clf.fit(x_context, y_context)
            proba = clf.predict_proba(x_query)
        except (RuntimeError, MemoryError) as exc:  # includes torch OOM
            log.error("TabICL inference failed: %s", type(exc).__name__)
            raise ModelUnavailableError("TabICL inference failed") from exc
        positive = list(clf.classes_).index(1)
        scores = np.asarray(proba[:, positive], dtype=np.float64)
        if not np.isfinite(scores).all():
            raise ModelUnavailableError("TabICL returned non-finite scores")
        return scores


TABICL_REPO = "jingang/TabICL"


def download_checkpoint(dest_dir: Path, filename: str, expected_sha256: str) -> Path:
    """Fetch the official checkpoint from Hugging Face and verify its pinned digest."""
    from huggingface_hub import hf_hub_download

    dest_dir.mkdir(parents=True, exist_ok=True)
    path = Path(hf_hub_download(repo_id=TABICL_REPO, filename=filename, local_dir=dest_dir))
    if _sha256(path) != expected_sha256:
        path.unlink()
        raise ModelUnavailableError("Downloaded TabICL checkpoint failed digest verification")
    return path


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while block := handle.read(1 << 20):
            digest.update(block)
    return digest.hexdigest()


def propagate_scores(ontology: Ontology, raw: Mapping[str, float]) -> dict[str, tuple[float, bool]]:
    """Parent score = max(own raw score, raw scores of scored descendants).

    Only terms that were scored are returned (no new terms are introduced); the flag is
    True where the final score comes from a descendant.
    """
    final = {go_id: (score, False) for go_id, score in raw.items()}
    for child, score in raw.items():
        for ancestor in ontology.ancestors(child):
            if ancestor in final and score > final[ancestor][0]:
                final[ancestor] = (score, True)
    return final
