"""Data-drift monitoring with the Population Stability Index (PSI).

PSI compares how a feature is distributed in a reference sample (e.g. the training data)
against newer data. Common rule of thumb: < 0.1 stable, 0.1-0.25 moderate shift, > 0.25 major shift.
It only says "the inputs changed", not that model quality dropped.
"""
import numpy as np
import pandas as pd

EPS = 1e-4  # avoids log(0) when a bin is empty
STABLE, MODERATE = 0.1, 0.25


def _psi_from_props(expected: np.ndarray, actual: np.ndarray) -> float:
    e = np.clip(expected, EPS, None)
    a = np.clip(actual, EPS, None)
    return float(np.sum((a - e) * np.log(a / e)))


def psi_numeric(reference, current, bins: int = 10) -> float:
    """Bin edges come from reference quantiles, so each reference bin holds ~1/bins of the data."""
    ref = pd.Series(reference).dropna().to_numpy(dtype=float)
    cur = pd.Series(current).dropna().to_numpy(dtype=float)
    if len(ref) == 0 or len(cur) == 0:
        raise ValueError("reference and current need at least one non-null value")
    edges = np.unique(np.quantile(ref, np.linspace(0, 1, bins + 1)))
    if len(edges) < 3:  # near-constant feature: fall back to a single "same vs different" comparison
        return _psi_from_props(np.array([1.0]), np.array([float(np.mean(np.isclose(cur, ref[0])))]))
    edges[0], edges[-1] = -np.inf, np.inf  # values outside the reference range land in the end bins
    e = np.histogram(ref, bins=edges)[0] / len(ref)
    a = np.histogram(cur, bins=edges)[0] / len(cur)
    return _psi_from_props(e, a)


def psi_categorical(reference, current) -> float:
    ref = pd.Series(reference).fillna("__missing__").astype(str)
    cur = pd.Series(current).fillna("__missing__").astype(str)
    if ref.empty or cur.empty:
        raise ValueError("reference and current must not be empty")
    cats = sorted(set(ref) | set(cur))
    e = ref.value_counts(normalize=True).reindex(cats, fill_value=0).to_numpy()
    a = cur.value_counts(normalize=True).reindex(cats, fill_value=0).to_numpy()
    return _psi_from_props(e, a)


def status(value: float) -> str:
    return "stable" if value < STABLE else "moderate" if value < MODERATE else "drift"


def drift_report(reference: pd.DataFrame, current: pd.DataFrame, columns=None, bins: int = 10) -> pd.DataFrame:
    """One row per shared column, sorted by PSI (largest shift first)."""
    cols = list(columns) if columns is not None else [c for c in reference.columns if c in current.columns]
    missing = [c for c in cols if c not in reference.columns or c not in current.columns]
    if missing:
        raise KeyError(f"columns missing from one of the frames: {missing}")
    rows = []
    for c in cols:
        numeric = pd.api.types.is_numeric_dtype(reference[c]) and pd.api.types.is_numeric_dtype(current[c])
        value = psi_numeric(reference[c], current[c], bins) if numeric else psi_categorical(reference[c], current[c])
        rows.append({"column": c, "kind": "numeric" if numeric else "categorical", "psi": round(value, 4),
                     "status": status(value)})
    return pd.DataFrame(rows).sort_values("psi", ascending=False).reset_index(drop=True)
