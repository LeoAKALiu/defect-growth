"""Dual-view area re-measurement with illumination/texture verification and reverse localization.

Implements the paper's self-contained, training-free (no task-specific training) dual-view
verification stage on a registered 1024 x 1024 common-scale image pair:
1. Local photometric/texture discrepancy maps (structure, contrast, log-detail).
2. Local texture-guided area proposal P and illumination-vs-texture check.
3. Smooth illumination neutralization (re-propagation W) and multi-scale log-contrast
   transform (re-propagation V), plus shift-tolerant edge mismatch D and local excess M.
4. Excess-extrapolation gate (Eq. 5) with optional frozen visual-encoder excess E.
5. Consistent-shrinkage reverse localization (masks L, J), adjacent novel zone G (Eq. 6),
   and dual output masks F = A union G (persistent) vs F_0 = (A intersect L) union G
   (observed overlap only) for assumption-sensitivity auditing.
"""

from __future__ import annotations

import math
from typing import Any, Callable, Protocol

import cv2
import numpy as np


class PairTracker(Protocol):
    """Minimal interface for a video-memory promptable segmentation backbone."""

    def predict_box(
        self, frame_early_bgr: np.ndarray, frame_late_bgr: np.ndarray, box_xyxy: list[float]
    ) -> tuple[np.ndarray, np.ndarray]: ...

    def predict_mask(
        self, frame_early_bgr: np.ndarray, frame_late_bgr: np.ndarray, mask_early: np.ndarray
    ) -> np.ndarray: ...


# ---------------------------------------------------------------------------
# Basic image & geometry helpers
# ---------------------------------------------------------------------------

def _to_gray(bgr: np.ndarray) -> np.ndarray:
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)


def _to_bgr(gray: np.ndarray) -> np.ndarray:
    return cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)


def _rs(arr: np.ndarray, size: int = 256) -> np.ndarray:
    interp = cv2.INTER_AREA if arr.shape[0] > size else cv2.INTER_LINEAR
    return cv2.resize(arr, (size, size), interpolation=interp)


def _dist(mask: np.ndarray) -> np.ndarray:
    return cv2.distanceTransform(np.uint8(mask), cv2.DIST_L2, 5)


def _box_mean(arr: np.ndarray, ksize: int) -> np.ndarray:
    return cv2.boxFilter(arr, -1, (ksize, ksize), normalize=True, borderType=cv2.BORDER_REFLECT)


def _avg(arr: np.ndarray, mask: np.ndarray) -> float:
    return float(cv2.mean(arr, mask.view(np.uint8))[0]) if np.any(mask) else 0.0


def _quant(arr: np.ndarray, mask: np.ndarray, q: float = 0.5) -> float:
    return float(np.quantile(arr[mask], q)) if np.any(mask) else 0.0


def _geometry(early_mask: np.ndarray, late_mask: np.ndarray):
    n = int(cv2.countNonZero(early_mask.view(np.uint8)))
    area_late = int(cv2.countNonZero(late_mask.view(np.uint8)))

    def shrink(m: np.ndarray) -> np.ndarray:
        v = _rs(m.astype(np.float32), 256)
        return v >= min(0.5, float(v.max()))

    a256, b256 = shrink(early_mask), shrink(late_mask)
    radius = max(1.0, math.sqrt(n / (16.0 * math.pi)))
    d_out = _dist(~a256) / radius
    d_in = _dist(a256) / radius
    ring = (d_out > 1.5) & (d_out <= 2.5)
    core = d_in >= min(0.2, float(d_in.max()) * 0.75)
    gain = (~a256) & b256
    inter = a256 & b256
    return n, area_late, a256, b256, d_out, d_in, ring, core, gain, inter, radius


# ---------------------------------------------------------------------------
# Stage 1: Photometric & texture discrepancy maps
# ---------------------------------------------------------------------------

def photometric_maps(first_bgr: np.ndarray, last_bgr: np.ndarray) -> dict[str, np.ndarray]:
    """Compute structure, contrast, and high-frequency log-detail discrepancy maps."""
    a = _rs(_to_gray(first_bgr), 256).astype(np.float32)
    b = _rs(_to_gray(last_bgr), 256).astype(np.float32)
    good = (a > 2) & (b > 2)
    if good.sum() > 50:
        lo1, med1, hi1 = np.percentile(a[good], [10, 50, 90])
        lo2, med2, hi2 = np.percentile(b[good], [10, 50, 90])
        scale = np.clip((hi2 - lo2) / max(hi1 - lo1, 5.0), 0.5, 2.0)
        a = ((a - med1) * scale + med2).astype(np.float32)

    def local_residual(w: int) -> np.ndarray:
        ma = _box_mean(a, w)
        va = np.maximum(0.0, _box_mean(a * a, w) - ma * ma)
        loss = np.ones_like(a)
        for dy in (-1, 0, 1):
            for dx in (-1, 0, 1):
                p = np.roll(b, (dy, dx), (0, 1))
                mb = _box_mean(p, w)
                vb = np.maximum(0.0, _box_mean(p * p, w) - mb * mb)
                cov = _box_mean(a * p, w) - ma * mb
                q = 1.0 - (2.0 * cov + 16.0) / (va + vb + 16.0)
                loss = np.minimum(loss, q)
        return np.clip(loss, 0.0, 1.0)

    structure = np.sqrt(local_residual(7) * local_residual(15))
    abs_diff = np.sqrt(np.maximum(_box_mean((a - b) ** 2, 7), 0.0))
    contrast = abs_diff / (abs_diff + np.maximum(6.0, _box_mean(abs_diff, 45)))

    def detail_channel(bgr: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        luma = _rs(_to_gray(bgr), 512)
        log_im = np.log(np.maximum(luma, 1).astype(np.float32))
        hp = log_im - cv2.GaussianBlur(log_im, (0, 0), 2.0)
        return np.tanh(hp / 0.05), luma > 2

    da, va = detail_channel(first_bgr)
    db, vb = detail_channel(last_bgr)
    aa = _box_mean(da * da, 11)
    bb_pad = np.pad(_box_mean(db * db, 11), 2, mode="reflect")
    db_pad = np.pad(db, 2, mode="reflect")
    vb_pad = np.pad(vb, 2, mode="reflect")
    best = np.zeros_like(da)
    for dy in range(5):
        for dx in range(5):
            sl = np.s_[dy : dy + 512, dx : dx + 512]
            cos = (_box_mean(da * db_pad[sl], 11) + 0.01) / (
                np.sqrt(np.maximum(0.0, aa * bb_pad[sl])) + 0.01
            )
            np.maximum(best, np.where(vb_pad[sl], cos, 0.0), out=best)
    detail = np.where(va & vb_pad[2:-2, 2:-2], np.clip(1.0 - best, 0.0, 1.0), 0.0).astype(np.float32)

    return {
        "structure": np.where(good, structure, 0.0).astype(np.float32),
        "contrast": np.where(good, contrast, 0.0).astype(np.float32),
        "detail": detail,
    }


# ---------------------------------------------------------------------------
# Stage 2: Local texture-guided proposal & illumination filter
# ---------------------------------------------------------------------------

def _ordering(early: np.ndarray, late: np.ndarray, mode: str = "retain", scale: float = 0.10) -> np.ndarray:
    h, w = early.shape
    ys, xs = np.nonzero(late | early)
    r = max(1.0, math.sqrt(float(late.sum()) / math.pi))
    pad = int(math.ceil(1.8 * r)) + 16
    y0, y1 = max(0, int(ys.min()) - pad), min(h, int(ys.max()) + pad + 1)
    x0, x1 = max(0, int(xs.min()) - pad), min(w, int(xs.max()) + pad + 1)
    b0 = late[y0:y1, x0:x1]
    score = cv2.GaussianBlur(np.float32(b0), (0, 0), max(1.0, scale * r), borderType=cv2.BORDER_CONSTANT)
    if mode == "retain":
        score = score + b0
    dist_map = cv2.distanceTransform((~b0).view(np.uint8), cv2.DIST_L2, 3)
    score = np.where(score > 0, score, -dist_map)
    iy, ix = np.nonzero((dist_map <= max(3.0, r)) | b0)
    idx = (iy + y0) * w + (ix + x0)
    return idx[np.argsort(-score[iy, ix], kind="stable")]


def assign_area(early: np.ndarray, late: np.ndarray, target_area: int, mode: str = "retain", scale: float = 0.10) -> np.ndarray:
    """Adjust mask `late` to `target_area` pixels prioritized by local Gaussian occupancy."""
    target = max(1, min(early.size, int(target_area)))
    if target == int(late.sum()):
        return late.copy()
    idx = _ordering(early, late, mode, scale)
    if target > len(idx):
        unseen = np.ones(early.size, dtype=bool)
        unseen[idx] = False
        extra = np.flatnonzero(unseen)
        dm = cv2.distanceTransform((~late).view(np.uint8), cv2.DIST_L2, 3).ravel()[extra]
        idx = np.r_[idx, extra[np.argsort(dm, kind="stable")]]
    out = np.zeros_like(late, dtype=bool)
    out.flat[idx[:target]] = True
    return out


def _region_stats(geom, maps: dict[str, np.ndarray]) -> tuple[dict[str, float], dict[str, float]]:
    n, area_b, a256, b256, d_out, d_in, ring, core, gain, inter, radius = geom
    detail256 = _rs(maps["detail"], 256)
    struct = maps["structure"]
    contrast = maps["contrast"]
    dh = np.sqrt(struct * detail256)
    k3 = np.cbrt(struct * detail256 * contrast)

    def _mean(arr: np.ndarray, m: np.ndarray) -> float:
        return float(cv2.mean(arr, m.view(np.uint8))[0]) if np.any(m) else 0.0

    def _region_summary(signals: dict[str, np.ndarray]) -> dict[str, float]:
        ext = d_out > 0
        inner = a256 & (d_in < 0.35)
        dist_b = _dist(~b256) / radius
        collar = (~(a256 | b256)) & (dist_b < 0.5)
        regs = {"i": inter, "g": gain, "a": inner, "e": core, "f": ring, "c": collar, "l": a256 & ~b256}
        for tag, thr in zip("1234", (0.1, 0.25, 0.5, 1.0)):
            q = ext & (d_out <= max(thr, 1.45 / radius))
            regs["o" + tag] = q
            regs["g" + tag] = q & b256
            regs["c" + tag] = q & ~b256
        out = {f"p_{k}": float(cv2.countNonZero(m.view(np.uint8))) * 16.0 / n for k, m in regs.items()}
        for sname, arr in signals.items():
            arr_c = np.ascontiguousarray(arr)
            for k, m in regs.items():
                vals = arr_c[m]
                if vals.size == 0:
                    ave = hi = mass = 0.0
                else:
                    ave = float(vals.mean(dtype=np.float64))
                    hi = float(np.count_nonzero(vals > 0.5) / vals.size)
                    mass = float(np.maximum(2.0 * vals - 1.0, 0.0).mean(dtype=np.float64))
                out[f"{sname}r_{k}"] = ave
                out[f"{sname}s_{k}"] = hi
                out[f"{sname}t_{k}"] = mass
        return out

    qprof = _region_summary({"d": struct, "h": detail256, "x": dh, "k": k3})

    # Local texture discrepancy features for support gating
    ev: dict[str, float] = {
        "a": float(n),
        "baseline": float(area_b),
        "g": float(np.mean(k3[gain])) if np.any(gain) else 0.0,
        "f": float(np.mean(k3[ring])) if np.any(ring) else 0.0,
        "p": float(gain.sum() * 16.0 / n),
        "supported": float(bool(gain.any() and inter.any() and ring.any())),
    }
    base_h = float(np.mean(detail256[inter])) if np.any(inter) else 0.0
    residual = np.maximum(detail256[gain].astype(np.float64) - base_h, 0.0) if np.any(gain) else np.zeros(0)
    ev["mass"] = ev["p"] * (math.sqrt(float(np.mean(residual ** 2))) if residual.size else 0.0)

    # Proposal area P
    def _excess(ch: str, reg: str, bg: str) -> tuple[float, float]:
        floor = max(qprof[f"{ch}_{k}"] for k in bg)
        return max(0.0, qprof[f"{ch}_{reg}"] - floor), max(0.1, 1.0 - floor)

    def _wt(ch: str, area_k: str, bg: str) -> float:
        mg = qprof["p_g"] * _excess(ch, "g", bg)[0]
        denom = mg + qprof[f"p_l"] * _excess(ch, "l", bg)[0] + qprof[f"p_{area_k}"] * _excess(ch, area_k, bg)[0] + 0.01
        return mg / denom

    x_sig = math.sqrt(_wt("hs", "c1", "if")) * math.sqrt(
        (qprof["p_g"] * _excess("hs", "g", "if")[0]) ** 2 / max(0.01, qprof["p_g"])
    )
    y_sig = math.sqrt(_wt("kt", "c", "i")) * qprof["p_g"] * _excess("kt", "g", "i")[0] / max(0.01, qprof["p_g"])
    v_rim, d_rim = _excess("hr", "o3", "il")
    u_sig = (v_rim / d_rim) * math.sqrt(qprof["p_g"] * qprof["hr_g"])

    z = math.log(area_b / n)
    mag = abs(z)
    curve = min(0.08, mag) + 1.125 * max(0.0, min(0.2, mag) - 0.08) + 0.125 * max(0.0, mag - 0.2)
    passive = n * math.exp(math.copysign(curve, z))
    near_mass = max(0.1 - mag, 0.0) * n
    w0 = passive + near_mass * (_excess("kt", "o2", "ilf")[0] / _excess("kt", "o2", "ilf")[1])
    w1 = w0 * math.exp(-math.copysign(0.01 * min(mag, 0.02), z))
    small = 0.25 * near_mass * (_excess("dr", "g", "if")[0] / _excess("dr", "g", "if")[1])
    active = x_sig > 0.27 or y_sig > 0.21 or u_sig > 0.09
    raw_extra = 1.5 * area_b * math.exp(-16.0 * max(0.0, area_b / n - 1.0))
    joint = float(np.count_nonzero(inter) * 16)
    bias = 0.125 * (n - joint) * max(0.0, z - 0.4)
    strong_area = area_b + min(0.5 * n, raw_extra) - bias
    proposal_area = max(1, min(early_size := (n + 1024 * 1024), round(strong_area if active else w1 + small)))
    proposal_area = min(1024 * 1024, proposal_area)

    ev.update(
        {
            "reserve": float(proposal_area),
            "strong": float(active),
            "direct": float(x_sig > 0.27 or y_sig > 0.21),
            "edge": float(u_sig),
            "loss": float(qprof["p_l"]),
            "collar": float(qprof["p_c"]),
            "exterior": float(qprof["dr_c"]),
            "structure": float(qprof["dr_g"]),
            "x_sig": float(x_sig),
            "y_sig": float(y_sig),
            "early_size": float(early_size),
        }
    )
    return ev, qprof


def illumination_filter_index(
    early_mask: np.ndarray, late_mask: np.ndarray, maps: dict[str, np.ndarray]
) -> float:
    """Compute the illumination-vs-texture index used by the single-stage light filter (>1/12)."""
    if not early_mask.any() or not late_mask.any():
        return 0.0
    geom = _geometry(early_mask, late_mask)
    _, _, _, _, _, _, ring, _, gain, inter, radius = geom
    if not (gain.any() and inter.any() and ring.any()):
        return 0.0
    dist_g = _dist(gain)[gain].astype(np.float64)
    spread = max(float(np.quantile(dist_g, 0.90)) - 1.0, 0.0) / radius
    gap = maps["contrast"][gain].astype(np.float64) - _rs(maps["detail"], 256)[gain].astype(np.float64)
    return spread * max(float(gap.mean()), 0.0)


def illumination_check(
    early_mask: np.ndarray, late_mask: np.ndarray, maps: dict[str, np.ndarray], limit: float = 1.0 / 12.0
) -> bool:
    """Return True when the illumination-vs-texture index stays within `limit`."""
    return illumination_filter_index(early_mask, late_mask, maps) <= float(limit)


def local_texture_proposal(
    early_mask: np.ndarray,
    late_mask: np.ndarray,
    maps: dict[str, np.ndarray],
) -> tuple[np.ndarray, bool, bool, float, dict[str, float]]:
    """Compute local texture-compensated mask P, its support flags, and light-filter index."""
    if not early_mask.any() or not late_mask.any():
        return np.zeros_like(early_mask, dtype=bool), False, False, -1.0, {}
    geom = _geometry(early_mask, late_mask)
    ev, _ = _region_stats(geom, maps)
    n = int(ev["a"])
    area_b = int(ev["baseline"])
    reserve_area = int(ev["reserve"])
    trust = bool(
        ev["strong"]
        and area_b > n
        and ev["p"] <= 0.25
        and ev["collar"] > 0.0
        and (ev["exterior"] + ev["loss"]) < 0.18
    )
    if ev["strong"] and not ev["direct"]:
        detail256 = _rs(maps["detail"], 256)
        gain = geom[8]
        d_out = geom[4]
        edge_frac = float(detail256[gain & (d_out <= 1.5)].sum(dtype=np.float64) / max(1e-12, detail256[gain].sum(dtype=np.float64)))
    else:
        edge_frac = 1.0
    if not ev["supported"]:
        ok_tex = True
    elif ev["strong"]:
        ok_tex = bool(ev["direct"] or ev["edge"] * math.sqrt(edge_frac) > 0.09)
    else:
        ok_tex = bool(
            max(ev["structure"], ev["g"]) >= 0.20
            and ev["mass"] >= 0.02
            and ev["f"] ** 2 - ev["g"] ** 2 <= 0.30 ** 2 * ev["p"]
        )
    prop_mask = late_mask.copy() if trust else assign_area(early_mask, late_mask, reserve_area, "retain", 0.10)
    light_idx = illumination_filter_index(early_mask, late_mask, maps)
    ok_light = bool(ok_tex and light_idx <= 1.0 / 12.0)
    return prop_mask, ok_tex, ok_light, float(light_idx), ev


# ---------------------------------------------------------------------------
# Stage 3: Dual-view transforms, shift-tolerant mismatch D, & material excess M
# ---------------------------------------------------------------------------

def illumination_neutralize(
    gray_early: np.ndarray,
    gray_late: np.ndarray,
    early_mask: np.ndarray,
    maps: dict[str, np.ndarray],
) -> tuple[np.ndarray, np.ndarray]:
    """Remove smooth multiplicative illumination shift via texture-weighted log-ratio smoothing."""
    h_full, w_full = gray_late.shape
    x256 = _rs(gray_early.astype(np.float32), 256)
    y256 = _rs(gray_late.astype(np.float32), 256)
    valid = (x256 >= 5) & (x256 < 252) & (y256 >= 5) & (y256 < 252)
    log_ratio = np.log((x256 + 3.0) / (y256 + 3.0))
    detail = np.clip(_rs(maps["detail"], 256), 0.0, 1.0)
    w0 = (0.035 + (1.0 - detail) ** 3) * valid
    rho = max(5.0, math.sqrt(float(early_mask.sum()) / (16.0 * math.pi)))

    def smooth(z: np.ndarray, sigma: float) -> np.ndarray:
        return cv2.GaussianBlur(z, (0, 0), max(1.0, sigma))

    def weighted_avg(w: np.ndarray, sigma: float, init: np.ndarray | float) -> np.ndarray:
        den = smooth(w, sigma)
        return (smooth(w * log_ratio, sigma) + init * 0.003) / (den + 0.003)

    field = weighted_avg(w0, 0.20 * rho, 0.0)
    for frac in (0.16, 0.12, 0.08):
        rw = w0 / (1.0 + ((log_ratio - field) / 0.18) ** 2)
        field = weighted_avg(rw, frac * rho, field)
    field = np.clip(field, -1.0, 1.0).astype(np.float32)
    gain = cv2.resize(field, (w_full, h_full), interpolation=cv2.INTER_LINEAR)
    corrected = np.clip(np.rint((gray_late.astype(np.float32) + 3.0) * np.exp(gain) - 3.0), 0, 255).astype(np.uint8)
    return corrected, field


def contrast_view(gray: np.ndarray) -> np.ndarray:
    """Multi-scale local log-contrast normalized 3-channel uint8 view."""
    log_im = np.log(gray.astype(np.float32) + 4.0)
    channels = [log_im - cv2.GaussianBlur(log_im, (0, 0), s) for s in (2.5, 8.0, 24.0)]
    norm = np.array([0.095, 0.14, 0.21], dtype=np.float32)
    stacked = np.stack(channels, axis=2) / norm
    return np.clip(np.rint(127.5 + 122.0 * np.tanh(stacked)), 0, 255).astype(np.uint8)


def local_correspondence_mismatch(
    gray_early: np.ndarray, gray_late: np.ndarray, early_mask: np.ndarray
) -> dict[str, float]:
    """Compute shift-tolerant local correlation mismatch D along the early contour (Section 2.4)."""
    x = _rs(np.log(gray_early.astype(np.float32) + 6.0), 512)
    y = _rs(np.log(gray_late.astype(np.float32) + 6.0), 512)

    def stats9(arr: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        mu = cv2.blur(arr, (9, 9))
        var = np.maximum(cv2.blur(arr * arr, (9, 9)) - mu * mu, 0.0)
        return mu, var

    mx, vx = stats9(x)
    my, vy = stats9(y)
    py = np.pad(y, 2, mode="reflect")
    pm = np.pad(my, 2, mode="reflect")
    pv = np.pad(vy, 2, mode="reflect")
    best_rho = np.zeros_like(vx)
    min_res = np.full_like(vx, 100.0)
    for dy in range(5):
        for dx in range(5):
            sl = np.s_[dy : dy + 512, dx : dx + 512]
            cov = np.maximum(cv2.blur(x * py[sl], (9, 9)) - mx * pm[sl], 0.0)
            rho = np.clip(cov / np.sqrt(vx * pv[sl] + 1e-10), 0.0, 1.0)
            np.maximum(best_rho, rho, out=best_rho)
            np.minimum(min_res, (vx + pv[sl]) * (1.0 - rho), out=min_res)
    sigma_min = np.minimum(np.sqrt(vx), np.sqrt(vy))
    uncoupled = _rs((1.0 - best_rho) * sigma_min / (0.03 + sigma_min), 256)
    res_map = _rs(np.sqrt(np.maximum(0.0, min_res)), 256)

    a256 = _rs(early_mask.astype(np.float32), 256) > 0.33
    if not a256.any():
        return {"D": 0.0, "res_unique": 0.0, "res_power": 0.0}
    r = max(4.0, math.sqrt(float(early_mask.sum()) / (16.0 * math.pi)))
    d_out = _dist(~a256) / r
    d_in = _dist(a256) / r
    valid = (_rs(gray_early, 256) > 6) & (_rs(gray_late, 256) > 6)
    outer = valid & (d_out >= 0.8) & (d_out <= 1.8)
    inner = a256 & valid
    skin = inner & (d_in <= max(1.5 / r, 0.09))
    if not (outer.any() and inner.any() and skin.any()):
        return {"D": 0.0, "res_unique": 0.0, "res_power": 0.0}

    k = max(2, round(0.15 * r))
    reach = (~a256) & valid
    sw = cv2.blur(reach.astype(np.float32), (2 * k + 1, 2 * k + 1))

    def spread_stats(vmap: np.ndarray) -> tuple[float, float, float]:
        spot = cv2.blur(vmap * reach, (2 * k + 1, 2 * k + 1)) / np.maximum(sw, 0.15)
        vals = np.sort(spot[skin])
        top_n = max(1, round(0.15 * vals.size))
        peak = float(np.mean(vals[-top_n:]))
        ref90 = float(np.quantile(spot[outer], 0.90))
        med_in = float(np.median(vmap[inner]))
        return float(vals.std()), peak - max(med_in, ref90), peak - float(np.median(vals))

    s_unc, _, _ = spread_stats(uncoupled)
    s_res, r_uniq, r_pow = spread_stats(res_map)
    return {
        "D": math.sqrt(max(0.0, s_unc * s_res)),
        "res_unique": r_uniq,
        "res_power": r_pow,
    }


def edge_profile_score(
    gray_early: np.ndarray,
    gray_late: np.ndarray,
    early_mask: np.ndarray,
    late_mask: np.ndarray,
) -> float:
    """Normal-directed paired edge-profile disappearance score."""
    a512 = _rs(early_mask.astype(np.float32), 512) > 0.5
    b512 = _rs(late_mask.astype(np.float32), 512) > 0.5
    if not (a512.any() and b512.any()):
        return 0.0
    r = max(12.0, math.sqrt(int(early_mask.sum()) / (4.0 * math.pi)))
    sdf = cv2.GaussianBlur(_dist(~a512) - _dist(a512), (0, 0), max(0.8, 0.05 * r))
    gy, gx = np.gradient(sdf)
    ys, xs = np.nonzero(a512 & (sdf >= -1.1) & (np.hypot(gx, gy) > 0.2))
    if ys.size < 8:
        return 0.0
    norm = np.maximum(0.01, np.hypot(gx[ys, xs], gy[ys, xs]))
    u, v = gx[ys, xs] / norm, gy[ys, xs] / norm
    step = np.arange(-13, 22, dtype=np.float32)[None, :] * max(0.8, 0.022 * r)
    tx = xs[:, None] + u[:, None] * step
    ty = ys[:, None] + v[:, None] * step
    inside = (tx.min(1) > 4) & (ty.min(1) > 4) & (tx.max(1) < 507) & (ty.max(1) < 507)

    def sample(img: np.ndarray, tang: float = 0.0) -> np.ndarray:
        return cv2.remap(
            img,
            np.float32(tx - tang * v[:, None]),
            np.float32(ty + tang * u[:, None]),
            cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_REPLICATE,
        )

    orig = sample(a512.astype(np.float32))
    other = sample(b512.astype(np.float32))
    elig = inside & (orig[:, 8:14].mean(1) > 0.7) & (orig[:, 15:22].mean(1) < 0.3)
    if elig.sum() < 6:
        return 0.0
    near = elig & (other[:, 15:24].mean(1) > 0.35)
    if not near.any():
        return 0.0

    def trace(im: np.ndarray) -> list[np.ndarray]:
        z = cv2.GaussianBlur(np.log(_rs(im, 512).astype(np.float32) + 4.0), (0, 0), max(0.85, 0.017 * r))
        return [sample(z, m * 0.026 * r) for m in (-1.0, 0.0, 1.0)]

    z1, z2 = trace(gray_early), trace(gray_late)
    grad = lambda z: z[:, 4:] + z[:, 3:-1] - z[:, 1:-3] - z[:, :-4]
    h1, h2 = grad(sum(z1) / 3.0), grad(sum(z2) / 3.0)
    open0 = h1[:, 8:15]
    p = open0[np.arange(ys.size), np.argmax(np.abs(open0), axis=1)]
    strength = np.abs(p)
    old = np.maximum(0.0, np.max(h2[:, 6:17] * np.sign(p)[:, None], axis=1))
    disappear = np.clip((strength - old) / (0.1 + strength), 0.0, 1.0)

    def unit(arr: np.ndarray) -> np.ndarray:
        c = arr - arr.mean(1, keepdims=True)
        return c / np.sqrt((c * c).sum(1, keepdims=True) + 0.025)

    p0 = unit(z1[1][:, 7:21])
    keep = np.maximum.reduce([(p0 * unit(z[:, 7 + k : 21 + k])).sum(1) for z in z2 for k in range(-3, 4)])
    fresh = (1.0 - keep) * strength / (0.15 + strength)
    return float((fresh * disappear)[near].mean())


def extract_encoder_excess(
    encoder: Any,
    gray_early: np.ndarray,
    gray_late: np.ndarray,
    early_mask: np.ndarray,
    late_mask: np.ndarray,
) -> float:
    """Compute mid-layer frozen encoder local feature excess E (only called for Eq. 5 excess)."""
    import torch
    import torch.nn.functional as F
    from romav2.normalizers import imagenet

    ys, xs = np.nonzero(early_mask)
    if ys.size == 0 or not late_mask.any():
        return 0.0
    side = min(1024, max(192, int(math.ceil(2.25 * max(int(xs.max() - xs.min() + 1), int(ys.max() - ys.min() + 1))))))
    y0 = max(0, min(1024 - side, (int(ys.max() + ys.min()) + 1 - side) // 2))
    x0 = max(0, min(1024 - side, (int(xs.max() + xs.min()) + 1 - side) // 2))
    sl = np.s_[y0 : y0 + side, x0 : x0 + side]

    def area32(m: np.ndarray) -> np.ndarray:
        return cv2.resize(m[sl].astype(np.float32), (32, 32), interpolation=cv2.INTER_AREA)

    interp = cv2.INTER_AREA if side >= 512 else cv2.INTER_LINEAR
    imgs = np.stack([cv2.resize(gray_early[sl], (512, 512), interpolation=interp), cv2.resize(gray_late[sl], (512, 512), interpolation=interp)])
    a32, b32, i32 = area32(early_mask), area32(late_mask), area32(early_mask & late_mask)
    v32 = area32((gray_early > 3) & (gray_late > 3))
    ext = np.clip(1.0 - a32 - b32 + i32, 0.0, 1.0)
    ker = np.ones((3, 3), np.uint8)
    inner_mass = float((i32 * i32 * v32 + 0.5 * cv2.erode(i32 * i32 * v32, ker)).sum())
    outer_mass = float((cv2.erode(ext, ker) ** 2 * v32).sum())
    if min(inner_mass, outer_mass) < 1e-6:
        return 0.0

    gain = np.maximum(0.0, b32 - i32) * v32
    rad = max(1.0, math.sqrt(float(a32.sum()) / math.pi))
    blur = lambda z: cv2.GaussianBlur(z, (0, 0), max(0.7, 0.20 * rad))
    near = blur(a32)
    w_map = gain * np.minimum(1.0, 4.0 * near)
    far = ext * (near < 0.01)
    core0 = (i32 * v32) ** 2
    front = w_map * np.sqrt(np.clip(1.0 - blur(ext), 0.01, 1.0))

    device = next(encoder.parameters()).device
    with torch.inference_mode():
        t = torch.as_tensor(imgs, device=device, dtype=torch.float32)[:, None].expand(-1, 3, -1, -1) / 255.0
        hidden = encoder.get_intermediate_layers(imagenet(t), n=(5, 11, 17, 23))
        excess_vals: list[float] = []
        for layer_t in hidden[1:3]:  # intermediate two layers
            h = F.normalize(layer_t.float(), dim=-1)
            ax, ay = h[0], h[1]
            grid = F.pad(ay.reshape(32, 32, -1).permute(2, 0, 1)[None], (1, 1, 1, 1), mode="replicate")[0].permute(1, 2, 0)
            nn_dist = (1.0 - torch.stack([(ax * grid[j : j + 32, i : i + 32].reshape_as(ax)).sum(1) for j in range(3) for i in range(3)]).amax(0)).reshape(32, 32).cpu().numpy()
            wmean = lambda z, w: float(np.sum(z * w, dtype=np.float64) / max(1e-8, float(w.sum(dtype=np.float64))))
            excess_vals.append(wmean(nn_dist, front) - 0.5 * (wmean(nn_dist, far) + wmean(nn_dist, core0)))
    return float(np.mean(excess_vals))


def material_excess_m(
    early_mask: np.ndarray,
    late_mask: np.ndarray,
    neutral_mask: np.ndarray,
    maps: dict[str, np.ndarray],
    gray_early: np.ndarray,
    gray_late: np.ndarray,
) -> float:
    """Compute normalized local texture excess M within 0.65r of early mask A (Section 2.4)."""
    if not (early_mask & neutral_mask).any():
        return 0.0
    n, _, a256, _, d_out, _, ring, _, gain, _, _ = _geometry(early_mask, late_mask)
    w256 = _rs(neutral_mask.astype(np.float32), 256) >= min(0.5, float(_rs(neutral_mask.astype(np.float32), 256).max()))
    ref = ring & (_rs(gray_early, 256) > 4) & (_rs(gray_late, 256) > 4)
    if not (ref.any() and gain.any()):
        return 0.0
    detail = _rs(maps["detail"], 256)
    struct = maps["structure"]
    innov = np.maximum(0.0, np.minimum(struct - _quant(struct, ref), detail - _quant(detail, ref)))
    near = w256 & (~a256) & (d_out <= 0.65)
    return float(np.sum(innov * near, dtype=np.float64) * 16.0 / n)


# ---------------------------------------------------------------------------
# Stage 4: Consistent-shrinkage reverse localization (Eq. 6)
# ---------------------------------------------------------------------------

def expanded_prompt_box(early_mask: np.ndarray) -> list[float]:
    """Expand early mask bounding box by 0.5 * r on all four sides."""
    h, w = early_mask.shape
    ys, xs = np.nonzero(early_mask)
    pad = math.sqrt(float(xs.size) / math.pi) / 2.0
    return [
        float(max(0.0, float(xs.min()) - pad)),
        float(max(0.0, float(ys.min()) - pad)),
        float(min(float(w - 1), float(xs.max()) + pad)),
        float(min(float(h - 1), float(ys.max()) + pad)),
    ]


def select_reverse_candidate(
    early_mask: np.ndarray,
    late_mask: np.ndarray,
    proposal_mask: np.ndarray,
    neutral_mask: np.ndarray,
    contrast_mask: np.ndarray,
) -> bool:
    """Return True when all forward masks consistently shrink below trigger bounds."""
    n = int(early_mask.sum())
    p = int(proposal_mask.sum())
    if not (early_mask.any() and late_mask.any() and 0 < 10 * p < 9 * n):
        return False
    if max(int(neutral_mask.sum()), int(contrast_mask.sum())) >= n:
        return False
    return min(int((early_mask & m).sum()) for m in (late_mask, neutral_mask, contrast_mask)) * 2 >= n


def reverse_localization_masks(
    early_mask: np.ndarray,
    late_rev_mask: np.ndarray,
    back_early_mask: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray] | None:
    """Validate reverse-localized masks (L, J) and extract novel region G (Eq. 6).

    Returns (persistent_mask F = A union G, observed_overlap F_0 = (A intersect L) union G,
    novel_mask G) or None if any consistency gate fails.
    """
    n = int(early_mask.sum())
    if n == 0 or not back_early_mask.any() or not late_rev_mask.any():
        return None
    if min(int((early_mask & z).sum()) for z in (late_rev_mask, back_early_mask)) * 10 < 9 * n:
        return None
    if 5 * int((late_rev_mask & back_early_mask).sum()) < 4 * int((late_rev_mask | back_early_mask).sum()):
        return None
    if 10 * abs(int(late_rev_mask.sum()) - int(back_early_mask.sum())) > int(back_early_mask.sum()):
        return None
    if int(late_rev_mask.sum()) <= n:
        return None
    near = _dist(~early_mask) <= 0.65 * math.sqrt(n / math.pi)
    novel = late_rev_mask & (~early_mask) & (~back_early_mask) & near
    unseen_early = int((early_mask & (~late_rev_mask)).sum())
    if int(novel.sum()) <= unseen_early or 20 * int(novel.sum()) <= n:
        return None
    persistent = early_mask | novel
    if int(persistent.sum()) > int(late_rev_mask.sum()):
        return None
    observed_overlap = (early_mask & late_rev_mask) | novel
    return persistent, observed_overlap, novel


# ---------------------------------------------------------------------------
# End-to-end single-pair entry point
# ---------------------------------------------------------------------------

def dual_remeasure(
    tracker: PairTracker,
    first_bgr: np.ndarray,
    last_bgr: np.ndarray,
    prompt_box: tuple[float, float, float, float] | list[float],
    *,
    encoder: Any | None = None,
    encoder_excess_fn: Callable[[Any, np.ndarray, np.ndarray, np.ndarray, np.ndarray], float] | None = None,
) -> dict[str, Any]:
    """Run the full dual-view area re-measurement pipeline on a registered 1024x1024 BGR pair."""
    if first_bgr.shape != last_bgr.shape or first_bgr.shape != (1024, 1024, 3):
        raise ValueError("Registered 1024 x 1024 x 3 uint8 BGR image pair required")
    if first_bgr.dtype != np.uint8 or last_bgr.dtype != np.uint8:
        raise ValueError("Images must have dtype uint8")

    a, b = tracker.predict_box(first_bgr, last_bgr, [float(v) for v in prompt_box])
    a = np.asarray(a, dtype=bool)
    b = np.asarray(b, dtype=bool)
    if not (a.any() and b.any()):
        return {
            "early_mask": a,
            "late_mask": b,
            "observed_overlap_mask": b.copy(),
            "area_early": int(a.sum()),
            "area_late": int(b.sum()),
            "area_ratio": None,
            "supported": False,
            "persistent_only_pixels": 0,
            "valid": False,
            "diagnostics": {"branch": "empty"},
        }

    maps = photometric_maps(first_bgr, last_bgr)
    prop_mask, ok_tex, ok_light, _, _ = local_texture_proposal(a, b, maps)
    gray_x, gray_y = _to_gray(first_bgr), _to_gray(last_bgr)
    n = int(a.sum())
    p_area = int(prop_mask.sum())
    b_area = int(b.sum())

    final_mask = prop_mask
    observed_mask = prop_mask.copy()
    supported = bool(ok_light)
    branch = "unchanged"
    excess_e = 0.0

    if not (a & b).any():
        # Disjoint initial masks: keep reading and mark localization risk
        branch = "disjoint_risk"
        final_mask = b
        observed_mask = b.copy()
        supported = False
    elif ok_tex and p_area > n:
        branch = "apparent_growth"
        corrected, _ = illumination_neutralize(gray_x, gray_y, a, maps)
        w_mask = np.asarray(tracker.predict_mask(_to_bgr(gray_x), _to_bgr(corrected), a.copy()), dtype=bool)
        v_mask = np.asarray(tracker.predict_mask(contrast_view(gray_x), contrast_view(gray_y), a.copy()), dtype=bool)

        mm = local_correspondence_mismatch(gray_x, gray_y, a)
        m_val = material_excess_m(a, b, w_mask, maps, gray_x, gray_y)
        edge_score = edge_profile_score(gray_x, gray_y, a, b)
        conc = mm["res_unique"] >= 0.06 or mm["res_power"] >= 0.10
        general_ok = (mm["D"] + m_val >= 0.04) and (ok_light or edge_score >= 0.06 or m_val >= 0.04 or conc)

        # Eq. (5) excess extrapolation gate
        seen_new = int((w_mask & (~a)).sum())
        old_lost = int((a & (~b)).sum())
        over_extrap = (p_area - b_area) > (seen_new + old_lost)
        if over_extrap:
            if encoder_excess_fn is not None and encoder is not None:
                excess_e = float(encoder_excess_fn(encoder, gray_x, gray_y, a, b))
            elif encoder is not None:
                excess_e = extract_encoder_excess(encoder, gray_x, gray_y, a, b)
            extra_ok = max(5.0 * m_val, excess_e) >= 0.10
        else:
            extra_ok = True

        if general_ok and extra_ok:
            final_mask = prop_mask
            supported = True
        else:
            final_mask = b if p_area > b_area else prop_mask
            supported = False

        # Quiet-change withdrawal: <=10% gain while both W and V stay within +/-5% of A
        f_area = int(final_mask.sum())
        w_area = int(w_mask.sum())
        v_area = int(v_mask.sum())
        if 0 < 10 * (f_area - n) <= n and 20 * max(abs(w_area - n), abs(v_area - n)) <= n:
            supported = False

        observed_mask = final_mask.copy()
    elif 0 < 10 * p_area < 9 * n and 2 * int((a & b).sum()) >= n:
        corrected, _ = illumination_neutralize(gray_x, gray_y, a, maps)
        w_mask = np.asarray(tracker.predict_mask(_to_bgr(gray_x), _to_bgr(corrected), a.copy()), dtype=bool)
        v_mask = np.asarray(tracker.predict_mask(contrast_view(gray_x), contrast_view(gray_y), a.copy()), dtype=bool)
        if (
            select_reverse_candidate(a, b, prop_mask, w_mask, v_mask)
            and 100 * max(b_area, int(w_mask.sum()), int(v_mask.sum())) < 90 * n
        ):
            rev_box = expanded_prompt_box(a)
            l_mask, j_mask = tracker.predict_box(_to_bgr(corrected), _to_bgr(gray_x), rev_box)
            l_mask = np.asarray(l_mask, dtype=bool)
            j_mask = np.asarray(j_mask, dtype=bool)
            iou_ja = int((a & j_mask).sum()) / max(1, int((a | j_mask).sum()))
            if iou_ja >= 0.50:
                rev_out = reverse_localization_masks(a, l_mask, j_mask)
                if rev_out is not None:
                    final_mask, observed_mask, _ = rev_out
                    supported = True
                    branch = "reverse_localized"

    area_late = int(final_mask.sum())
    return {
        "early_mask": a,
        "late_mask": final_mask,
        "observed_overlap_mask": observed_mask,
        "area_early": n,
        "area_late": area_late,
        "area_ratio": float(area_late / n) if n else None,
        "supported": bool(supported),
        "persistent_only_pixels": int((final_mask & (~observed_mask)).sum()),
        "valid": bool(n > 0 and area_late > 0),
        "diagnostics": {"branch": branch, "encoder_excess": excess_e},
    }
