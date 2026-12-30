"""Structure-adaptive finite-sample conformal calibration and alarm decoupling.

Corresponds to Eq. (2) and the decoupled alarm/review classification in Section 2.2:
- s_i = max(x_i, 1 / x_i), with missing measurements retained as +inf
- k = ceil((1 - 2 * alpha) * (m + 1)), q = s_(k)
- Holdout modes: leave-one-out ("loo"), shared-photo exclusion ("photo_disjoint"),
  and connected-component exclusion ("connected_component").
"""

from __future__ import annotations

from collections import defaultdict, deque
from dataclasses import dataclass
import math
from typing import Iterable, Mapping, Sequence

import numpy as np


def undirected_ratio(area_early: int | float | None, area_late: int | float | None) -> float:
    """Return undirected false-change ratio s = max(x, 1/x); missing/empty maps to +inf."""
    if area_early is None or area_late is None:
        return math.inf
    a = float(area_early)
    b = float(area_late)
    if not (math.isfinite(a) and math.isfinite(b)) or a <= 0 or b <= 0:
        return math.inf
    x = b / a
    return max(x, 1.0 / x)


@dataclass(frozen=True)
class CalibrationResult:
    """Output of finite-sample split-conformal alarm calibration (Eq. 2)."""

    limit_ratio: float
    limit_percent: float
    rank: int
    pool_size: int
    decidable: bool


def conformal_alarm_limit(
    ratios: Iterable[float],
    alpha: float = 0.05,
) -> CalibrationResult:
    """Compute finite-sample conformal order-statistic alarm ratio q (Eq. 2).

    Non-finite values (including NaN or missing readings encoded as +inf) are retained
    as +inf so missingness never artificially tightens the threshold.
    """
    if not (0.0 < alpha < 0.5):
        raise ValueError(f"alpha must lie in (0, 0.5), got {alpha}")
    cleaned = [
        float(v) if (v is not None and math.isfinite(float(v)) and float(v) >= 1.0) else math.inf
        for v in ratios
    ]
    m = len(cleaned)
    k = int(math.ceil((m + 1) * (1.0 - 2.0 * alpha) - 1e-12))
    if m == 0 or k > m:
        return CalibrationResult(math.inf, math.inf, k, m, False)
    vals = np.sort(np.asarray(cleaned, dtype=float))
    q = float(vals[k - 1])
    if not math.isfinite(q):
        return CalibrationResult(math.inf, math.inf, k, m, False)
    return CalibrationResult(q, float(100.0 * (q - 1.0)), k, m, True)


def _connected_component(idx: int, photo_sets: Sequence[frozenset[str]]) -> set[int]:
    photo_to_nodes: dict[str, list[int]] = defaultdict(list)
    for node, photos in enumerate(photo_sets):
        for p in photos:
            photo_to_nodes[p].append(node)
    visited = {idx}
    queue = deque([idx])
    while queue:
        cur = queue.popleft()
        for p in photo_sets[cur]:
            for nxt in photo_to_nodes[p]:
                if nxt not in visited:
                    visited.add(nxt)
                    queue.append(nxt)
    return visited


def calibrate_holdout(
    records: Sequence[Mapping[str, object]],
    *,
    mode: str = "photo_disjoint",
    alpha: float = 0.05,
) -> list[dict[str, object]]:
    """Compute within-structure holdout alarm limits for every defect location.

    Each record requires keys:
    - "id": unique location identifier
    - "photo_a", "photo_b": identifiers of the two photographs (used for disjoint modes)
    - "ratio": undirected ratio s_i (if absent, computed from "area_early" and "area_late")
    """
    if mode not in ("loo", "photo_disjoint", "connected_component"):
        raise ValueError(f"Unsupported holdout mode: {mode!r}")

    ratios: list[float] = []
    photo_sets: list[frozenset[str]] = []
    for rec in records:
        if "ratio" in rec and rec["ratio"] is not None:
            ratios.append(float(rec["ratio"]))
        else:
            ratios.append(undirected_ratio(rec.get("area_early"), rec.get("area_late")))
        photos = {str(rec[k]) for k in ("photo_a", "photo_b") if k in rec and rec[k] is not None}
        photo_sets.append(frozenset(photos))

    results: list[dict[str, object]] = []
    for i, rec in enumerate(records):
        if mode == "loo":
            excluded = {i}
        elif mode == "photo_disjoint":
            mine = photo_sets[i]
            excluded = {i} | {j for j, other in enumerate(photo_sets) if mine and (mine & other)}
        else:
            excluded = _connected_component(i, photo_sets)
        pool = [ratios[j] for j in range(len(records)) if j not in excluded]
        cal = conformal_alarm_limit(pool, alpha=alpha)
        results.append(
            {
                "id": rec["id"],
                "mode": mode,
                "excluded_count": len(excluded),
                "pool_size": cal.pool_size,
                "rank": cal.rank,
                "limit_ratio": cal.limit_ratio,
                "limit_percent": cal.limit_percent,
                "decidable": cal.decidable,
            }
        )
    return results


def classify_alarm(
    area_ratio: float | None,
    limit_ratio: float | None,
    supported: bool | None,
) -> str:
    """Decouple threshold exceedance from image-evidence confirmation (Section 2.2).

    Returns one of:
    - "undecidable": missing reading or non-finite threshold
    - "confirmed_alarm": x > q and Z = 1 (recommended for field inspection)
    - "pending_review": x > q and Z = 0 (keep reading, inspect alternate view)
    - "negative_exceedance": x < 1 / q (flag for repair, occlusion, or tracking failure)
    - "within_limit": 1 / q <= x <= q
    """
    if (
        area_ratio is None
        or limit_ratio is None
        or not math.isfinite(float(area_ratio))
        or float(area_ratio) <= 0.0
        or not math.isfinite(float(limit_ratio))
        or float(limit_ratio) < 1.0
    ):
        return "undecidable"
    x = float(area_ratio)
    q = float(limit_ratio)
    if x > q:
        return "confirmed_alarm" if bool(supported) else "pending_review"
    if x < 1.0 / q:
        return "negative_exceedance"
    return "within_limit"
