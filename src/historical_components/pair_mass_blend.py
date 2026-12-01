"""Data-free pinch/rest probability injection with pair-mass preservation."""
from __future__ import annotations

import numpy as np


def inject_pair_probability(
    probabilities: np.ndarray,
    specialist_positive_probability: np.ndarray,
    positive_index: int,
    negative_index: int,
    *,
    blend: float = 0.5,
) -> np.ndarray:
    """Blend a binary expert into a class pair without changing its total mass.

    Parameters
    ----------
    probabilities:
        Row-normalized multiclass probabilities, shape (n_rows, n_classes).
    specialist_positive_probability:
        Expert probability for ``positive_index``, shape (n_rows,).
    positive_index, negative_index:
        Distinct class columns forming the expert's binary pair.
    blend:
        Expert contribution in [0, 1].

    Returns
    -------
    np.ndarray
        A copy of the input probabilities with the selected pair redistributed.
    """
    p = np.asarray(probabilities, dtype=np.float64)
    q = np.asarray(specialist_positive_probability, dtype=np.float64)
    if p.ndim != 2 or q.shape != (len(p),):
        raise ValueError("Expected probabilities (n,c) and specialist probabilities (n,)")
    if not (0 <= positive_index < p.shape[1] and 0 <= negative_index < p.shape[1]):
        raise IndexError("Class index outside probability matrix")
    if positive_index == negative_index:
        raise ValueError("Positive and negative class indices must differ")
    if not 0.0 <= blend <= 1.0:
        raise ValueError("blend must be in [0, 1]")
    if not np.isfinite(p).all() or not np.isfinite(q).all():
        raise ValueError("Probabilities must be finite")
    if (p < 0).any() or (q < 0).any() or (q > 1).any():
        raise ValueError("Inputs must be probabilities")

    out = p.copy()
    pair_mass = p[:, positive_index] + p[:, negative_index]
    current = p[:, positive_index] / np.maximum(pair_mass, 1e-12)
    updated = (1.0 - blend) * current + blend * q
    out[:, positive_index] = pair_mass * updated
    out[:, negative_index] = pair_mass * (1.0 - updated)
    return out
