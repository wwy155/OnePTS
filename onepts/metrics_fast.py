"""Vectorised, exact re-implementation of the DiffPTS evaluation metrics.

Why this file exists
--------------------
The official `src/metrics/CRPS.py` loops in Python over every (B*O*N) row and
calls the `CRPS` package per row.  That dominates evaluation wall-clock and
makes the full sliding-window protocol (13k+ windows) impractical.

The `CRPS` package computes the *exact* empirical energy-form CRPS

    CRPS(F, y) = INT (F(x) - 1{x >= y})^2 dx

via piecewise integration of the empirical CDF.  For the empirical CDF of m
equally weighted points this is identical to the standard closed form
(Gneiting & Raftery 2007, Eq. 21)

    CRPS = (1/m) SUM_j |x_j - y| - (1/(2 m^2)) SUM_j SUM_k |x_j - x_k|

and with x sorted the double sum collapses to
    SUM_j SUM_k |x_j - x_k| = 2 SUM_k [ (k-1) x_k - c_k ],   c_k = SUM_{j<k} x_j
which is O(m log m) (one sort) and O(m) afterwards.

`verify_against_package()` checks this against the official package; the
numbers reported in the paper must come from the OFFICIAL implementation,
this file is used for the (numerically identical) fast path.
"""
from __future__ import annotations
import numpy as np


def crps_empirical(pred: np.ndarray, true: np.ndarray) -> np.ndarray:
    """Element-wise empirical CRPS.

    pred : (..., S) ensemble members
    true : (...)   observation
    returns: (...) one CRPS per leading index
    """
    x = np.sort(pred, axis=-1)
    m = x.shape[-1]
    t = true[..., None]
    # S1 = sum_j |x_j - y|
    below = np.minimum(x, t)
    above = np.maximum(x, t)
    s1 = (above - below).sum(axis=-1)
    # S2 = sum_j sum_k |x_j - x_k| = 2 * sum_k [(k-1) x_k - c_k]
    k = np.arange(1, m + 1, dtype=x.dtype)
    c = np.cumsum(x, axis=-1) - x                     # exclusive prefix sum
    s2 = 2.0 * np.sum((k - 1) * x - c, axis=-1)
    return s1 / m - s2 / (2.0 * m * m)


def crps_empirical_torch(pred, true):
    """Torch version, same formula. pred (...,S) torch, true (...) torch."""
    x, _ = torch_sort(pred)
    m = x.shape[-1]
    t = true.unsqueeze(-1)
    s1 = (torch.maximum(x, t) - torch.minimum(x, t)).sum(dim=-1)
    k = torch.arange(1, m + 1, device=x.device, dtype=x.dtype)
    c = torch.cumsum(x, dim=-1) - x
    s2 = 2.0 * ((k - 1) * x - c).sum(dim=-1)
    return s1 / m - s2 / (2.0 * m * m)


def torch_sort(t, dim=-1):
    return torch.sort(t, dim=dim)


def qice(preds: np.ndarray, targets: np.ndarray, n_bins: int = 10) -> float:
    """QICE, identical to src/metrics/QICE.py (mean |1/b - coverage_b|)."""
    p = preds.reshape(-1, preds.shape[-1])
    t = targets.reshape(-1)
    q = np.arange(n_bins + 1) * (100.0 / n_bins)
    yq = np.percentile(p, q, axis=1)                       # (n_bins+1, N)
    mem = ((t[None, :] - yq) > 0).astype(int)
    b = mem.sum(axis=0)
    cnt = np.array([(b == v).sum() for v in range(n_bins + 2)], dtype=np.float64)
    cnt[1] += cnt[0]
    cnt[-2] += cnt[-1]
    cnt = cnt[1:-1]
    ratio = cnt / cnt.sum()
    return float(np.abs(np.ones(n_bins) / n_bins - ratio).mean())


def prob_mse(preds: np.ndarray, targets: np.ndarray) -> float:
    return float(((preds.mean(axis=-1) - targets) ** 2).mean())


def prob_mae(preds: np.ndarray, targets: np.ndarray) -> float:
    return float(np.abs(preds.mean(axis=-1) - targets).mean())


def prob_rmse(preds: np.ndarray, targets: np.ndarray) -> float:
    return float(np.sqrt(((preds.mean(axis=-1) - targets) ** 2).mean()))


def verify_against_package(pred: np.ndarray, true: np.ndarray, n: int = 64):
    """Check the fast CRPS against the official `CRPS` package on n rows."""
    import CRPS.CRPS as pscore
    p = pred.reshape(-1, pred.shape[-1])
    t = true.reshape(-1)
    fast = crps_empirical(p, t)
    ref = np.array([pscore(p[i], t[i]).compute()[0] for i in range(n)])
    err = np.abs(fast[:n] - ref).max()
    return float(err), float(ref.mean()), float(fast[:n].mean())
