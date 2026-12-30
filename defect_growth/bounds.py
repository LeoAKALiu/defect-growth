"""Discrete pixel-count bounds and persistence-assumption sensitivity diagnostics.

Corresponds to Equations (3), (4), and (7) in the paper:
- Eq. (3): N* = floor(q * n) + 1
- Eq. (4): |F| <= U = |union_j K_j|, deficit d = max(0, N* - U)
- Eq. (7): |F_0 union R| >= N* <=> |R| >= N* - O, for 0 <= |R| <= H
"""

from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction
import math
from typing import Iterable

import numpy as np


def _as_exact_or_float(value: Fraction | float | int) -> Fraction | float:
    if isinstance(value, Fraction):
        if value <= 0:
            raise ValueError(f"alarm_ratio must be positive, got {value}")
        return value
    ratio = float(value)
    if not math.isfinite(ratio) or ratio <= 0:
        raise ValueError(f"alarm_ratio must be finite and positive, got {value!r}")
    return ratio


def min_late_area(early_area: int, alarm_ratio: Fraction | float | int) -> int:
    """Minimum integer late-mask area strictly exceeding q * n (Eq. 3)."""
    n = int(early_area)
    if n <= 0:
        raise ValueError(f"early_area must be positive, got {early_area}")
    q = _as_exact_or_float(alarm_ratio)
    product = q * n
    return math.floor(product) + 1


@dataclass(frozen=True)
class UnionBoundResult:
    """Result of comparing a candidate mask family's union area with N* (Eq. 4)."""

    early_area: int
    min_late_area: int
    union_area: int
    deficit: int
    reachable: bool


def candidate_union_deficit(
    early_area: int,
    alarm_ratio: Fraction | float | int,
    candidate_masks: Iterable[np.ndarray],
) -> UnionBoundResult:
    """Upper bound |F| <= |union_j K_j| and pixel deficit d = max(0, N* - U) (Eq. 4)."""
    n_star = min_late_area(early_area, alarm_ratio)
    union: np.ndarray | None = None
    for mask in candidate_masks:
        arr = np.asarray(mask, dtype=bool)
        if union is None:
            union = arr.copy()
        else:
            if arr.shape != union.shape:
                raise ValueError(f"mask shape mismatch: expected {union.shape}, got {arr.shape}")
            union |= arr
    if union is None:
        raise ValueError("candidate_masks must contain at least one mask")
    u = int(np.count_nonzero(union))
    deficit = max(0, n_star - u)
    return UnionBoundResult(
        early_area=int(early_area),
        min_late_area=n_star,
        union_area=u,
        deficit=deficit,
        reachable=(deficit == 0),
    )


@dataclass(frozen=True)
class PersistenceSensitivity:
    """Threshold sensitivity of exceedance to retaining unseen early pixels A \\ L (Eq. 7)."""

    early_area: int
    min_late_area: int
    observed_area: int
    unseen_area: int
    required_retained: int
    required_fraction: float
    margin_observed: int
    margin_persistent: int
    regime: str


def persistence_sensitivity(
    early_area: int,
    alarm_ratio: Fraction | float | int,
    observed_overlap: int,
    unseen_early: int,
) -> PersistenceSensitivity:
    """Quantify reliance on the persistence assumption for a fixed alarm threshold (Eq. 7).

    Regimes:
    - "observed_exceeds": O >= N* (exceedance requires no unseen early pixels)
    - "persistence_dependent": O < N* <= O + H (decision depends on retained subset R)
    - "unreachable": O + H < N* (even retaining all unseen early pixels stays within limit)
    """
    o = int(observed_overlap)
    h = int(unseen_early)
    if o < 0 or h < 0:
        raise ValueError("observed_overlap and unseen_early must be non-negative")
    n_star = min_late_area(early_area, alarm_ratio)
    req = max(0, n_star - o)
    if o >= n_star:
        regime = "observed_exceeds"
        frac = 0.0
    elif o + h < n_star:
        regime = "unreachable"
        frac = math.inf if h == 0 else req / h
    else:
        regime = "persistence_dependent"
        frac = 0.0 if h == 0 else req / h
    return PersistenceSensitivity(
        early_area=int(early_area),
        min_late_area=n_star,
        observed_area=o,
        unseen_area=h,
        required_retained=req,
        required_fraction=frac,
        margin_observed=o - n_star,
        margin_persistent=(o + h) - n_star,
        regime=regime,
    )
