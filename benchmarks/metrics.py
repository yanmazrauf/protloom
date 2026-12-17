"""Protein-level CAFA curves, ranking metrics and paired cluster resampling."""

import numpy as np

GRID = np.arange(0.001, 1, 0.001)
DRAWS = 5000


def curves(scores, truth):
    """Return target-level precision, recall and coverage over the CAFA threshold grid."""
    if not truth.any(axis=1).all():
        raise ValueError("No eligible ground truth for at least one target")

    def counts(values):
        return len(values) - np.searchsorted(np.sort(values), GRID)

    predicted = np.stack([counts(row) for row in scores])
    hits = np.stack([counts(row[mask]) for row, mask in zip(scores, truth, strict=True)])
    return np.stack((hits / np.maximum(1, predicted), hits / truth.sum(1)[:, None], predicted > 0))


def fmax(values, weights):
    """CAFA macro precision averages over covered proteins, recall over all targets."""
    precision, recall, covered = weights @ values
    precision /= np.maximum(1, covered)
    recall /= weights.sum(1)[:, None]
    return (2 * precision * recall / np.maximum(1e-15, precision + recall)).max(axis=1)


def average_precision(scores, truth):
    # Ties enter together. Unreturned positives still count in the denominator.
    ranked = np.argsort(-scores, kind="stable")
    ranked = ranked[scores[ranked] > 0]
    ends = np.flatnonzero(np.diff(scores[ranked], append=0))
    hits = truth[ranked].cumsum()[ends]
    return float(np.sum(np.diff(hits, prepend=0) * hits / (ends + 1)) / truth.sum())


def interval(samples):
    return [round(float(x), 5) for x in np.quantile(samples, [0.025, 0.975])]


def resample_weights(clusters, draws=DRAWS):
    """Sample sequence clusters and keep all their accessions together."""
    unique, inverse = np.unique(clusters, return_inverse=True)
    rng = np.random.default_rng(0)
    n = len(unique)
    return rng.multinomial(n, np.full(n, 1 / n), size=draws)[:, inverse]
