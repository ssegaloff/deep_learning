"""Scale features for hw3: an object's log radius, rank-mapped to a standard normal using the training split only."""

from pathlib import Path
from statistics import NormalDist

import numpy as np

# the standard library's inverse normal cdf: scipy is only an indirect dependency (through scikit-learn), so importing it would lean on someone else's requirements
_INV_CDF = np.vectorize(NormalDist().inv_cdf, otypes=[np.float64])


def load_radii(path: Path) -> dict[str, float]:
    with np.load(path) as d:
        ids, radius = d["ids"], d["radius"]
    # a duplicated id would silently keep one radius and drop the other
    if len(set(ids.tolist())) != len(ids):
        raise ValueError(f"{path} has duplicate ids")
    return dict(zip(ids.tolist(), radius.tolist()))


def radii_for(ids: np.ndarray, radius_by_id: dict[str, float]) -> np.ndarray:
    # matched by id, not row order, so the points file and the scale file can't drift apart unnoticed
    missing = [i for i in ids.tolist() if i not in radius_by_id]
    if missing:
        raise ValueError(f"{len(missing)} ids have no radius (first: {missing[0]}); rerun build_scales.py")
    return np.array([radius_by_id[i] for i in ids.tolist()], dtype=np.float64)


class QuantileNormal:
    """Map values to standard normal quantiles of their rank among the training values."""

    def __init__(self, values: np.ndarray, probs: np.ndarray):
        # stored as plain arrays so a checkpoint can carry the fitted map and the backend can rebuild it exactly
        self.values, self.probs = values, probs

    @classmethod
    def fit(cls, train: np.ndarray) -> "QuantileNormal":
        values, counts = np.unique(train, return_counts=True)
        # tied training values share their average rank, so identical radii map to one number
        start = np.concatenate([[0], np.cumsum(counts)[:-1]])
        mid_rank = start + (counts - 1) / 2
        # (rank + 0.5) / n keeps every probability strictly inside (0, 1), where the inverse normal cdf is finite
        return cls(values, (mid_rank + 0.5) / len(train))

    def __call__(self, x: np.ndarray) -> np.ndarray:
        # np.interp pins values outside the training range to the end probabilities: val or test can't exceed train's extremes
        # a single training value has nothing to interpolate between; it would map everything to 0
        if len(self.values) < 2:
            raise ValueError("need at least two distinct training values to fit a quantile map")
        return _INV_CDF(np.interp(x, self.values, self.probs)).astype(np.float32)
