"""Unit tests for dual-view re-measurement, conformal holdout calibration, and pixel bounds."""

from fractions import Fraction
import math
import unittest

import numpy as np

from defect_growth.bounds import (
    candidate_union_deficit,
    min_late_area,
    persistence_sensitivity,
)
from defect_growth.calibration import (
    calibrate_holdout,
    classify_alarm,
    conformal_alarm_limit,
    undirected_ratio,
)
from defect_growth.dual import (
    dual_remeasure,
    expanded_prompt_box,
    photometric_maps,
    reverse_localization_masks,
    select_reverse_candidate,
)


class BoundsTests(unittest.TestCase):
    def test_dam_cross_region_two_calibrations(self):
        # Exact numbers from Section 4.5 (photo-disjoint vs separate 14-site pool)
        n = 5908
        q_disjoint = Fraction(17695, 16564)
        self.assertEqual(min_late_area(n, q_disjoint), 6312)
        s_disjoint = persistence_sensitivity(n, q_disjoint, observed_overlap=6072, unseen_early=350)
        self.assertEqual(s_disjoint.regime, "persistence_dependent")
        self.assertEqual(s_disjoint.required_retained, 240)
        self.assertEqual(s_disjoint.margin_observed, -240)
        self.assertEqual(s_disjoint.margin_persistent, 110)

        q_pool = Fraction(28671, 27275)
        self.assertEqual(min_late_area(n, q_pool), 6211)
        s_pool = persistence_sensitivity(n, q_pool, observed_overlap=6072, unseen_early=350)
        self.assertEqual(s_pool.regime, "persistence_dependent")
        self.assertEqual(s_pool.required_retained, 139)

    def test_union_bound_deficit(self):
        m1 = np.zeros((10, 10), dtype=bool)
        m2 = np.zeros((10, 10), dtype=bool)
        m1[:3, :4] = True  # 12 px
        m2[:3, 2:6] = True  # 12 px, union = 18 px
        res = candidate_union_deficit(10, 2.0, [m1, m2])
        self.assertEqual(res.min_late_area, 21)
        self.assertEqual(res.union_area, 18)
        self.assertEqual(res.deficit, 3)
        self.assertFalse(res.reachable)


class CalibrationTests(unittest.TestCase):
    def test_minimum_pool_and_missing_at_14(self):
        self.assertFalse(conformal_alarm_limit([1.05] * 8).decidable)
        r9 = conformal_alarm_limit([1.01 * (i + 1) / 100 + 1.0 for i in range(9)])
        self.assertTrue(r9.decidable)
        self.assertEqual(r9.rank, 9)
        r14_ok = conformal_alarm_limit([1.02 + 0.01 * i for i in range(14)])
        self.assertTrue(r14_ok.decidable)
        self.assertEqual(r14_ok.rank, 14)
        r14_miss = conformal_alarm_limit([1.02 + 0.01 * i for i in range(13)] + [math.inf])
        self.assertFalse(r14_miss.decidable)

    def test_undirected_ratio_and_holdout_modes(self):
        self.assertAlmostEqual(undirected_ratio(100, 80), 1.25)
        self.assertAlmostEqual(undirected_ratio(80, 100), 1.25)
        self.assertTrue(math.isinf(undirected_ratio(100, 0)))

        records = [
            {"id": f"d{i}", "photo_a": f"p{i}", "photo_b": f"p{i+1}" if i < 2 else f"q{i}", "ratio": 1.05 + 0.01 * i}
            for i in range(15)
        ]
        loo = calibrate_holdout(records, mode="loo")
        pd = calibrate_holdout(records, mode="photo_disjoint")
        cc = calibrate_holdout(records, mode="connected_component")
        self.assertEqual(loo[0]["pool_size"], 14)
        self.assertEqual(pd[0]["pool_size"], 13)  # excludes d0 and d1 (share p1)
        self.assertEqual(cc[0]["pool_size"], 12)  # excludes d0, d1, d2 (chain p1, p2)

    def test_classify_alarm_decoupling(self):
        self.assertEqual(classify_alarm(None, 1.2, True), "undecidable")
        self.assertEqual(classify_alarm(1.3, math.inf, True), "undecidable")
        self.assertEqual(classify_alarm(1.3, 1.2, True), "confirmed_alarm")
        self.assertEqual(classify_alarm(1.3, 1.2, False), "pending_review")
        self.assertEqual(classify_alarm(0.8, 1.2, True), "negative_exceedance")
        self.assertEqual(classify_alarm(1.2, 1.2, True), "within_limit")


class StubTracker:
    """Deterministic mask-based stub tracker for CPU-only pipeline verification."""

    def __init__(self, box_fn, mask_fn):
        self._box_fn = box_fn
        self._mask_fn = mask_fn

    def predict_box(self, frame_early, frame_late, box_xyxy):
        return self._box_fn(frame_early, frame_late, box_xyxy)

    def predict_mask(self, frame_early, frame_late, mask_early):
        return self._mask_fn(frame_early, frame_late, mask_early)


def _disk(shape, cx, cy, r):
    yy, xx = np.ogrid[: shape[0], : shape[1]]
    return (xx - cx) ** 2 + (yy - cy) ** 2 <= r * r


class DualRemeasureTests(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(7)
        base = rng.integers(120, 150, size=(1024, 1024, 3), dtype=np.uint8)
        self.early_mask = _disk((1024, 1024), 512, 512, 60)
        base[self.early_mask] = rng.integers(30, 65, size=(int(self.early_mask.sum()), 3), dtype=np.uint8)
        self.img_early = base

    def test_photometric_maps_and_reverse_gates(self):
        maps = photometric_maps(self.img_early, self.img_early)
        self.assertEqual(maps["structure"].shape, (256, 256))
        self.assertEqual(maps["detail"].shape, (512, 512))
        self.assertTrue(np.isfinite(maps["structure"]).all())

        box = expanded_prompt_box(self.early_mask)
        self.assertLess(box[0], 512 - 60)
        self.assertGreater(box[2], 512 + 60)

        shrunk = _disk((1024, 1024), 512, 512, 50)  # area ratio ~0.69 < 0.90
        self.assertTrue(select_reverse_candidate(self.early_mask, shrunk, shrunk, shrunk, shrunk))

        # Construct mathematically consistent (A, L, J) passing all Eq. (6) gates:
        # |A \ L| = 120, |L ∩ J \ A| = 300 (>= |A \ L|), |G| = |L \ (A ∪ J)| >= 650 (> 0.05n, > |A \ L|)
        ys, xs = np.ogrid[:1024, :1024]
        bite = (xs < 460) & (np.abs(ys - 512) < 25)
        j_ext = (xs >= 570) & (xs < 582) & (np.abs(ys - 512) < 16)
        g_lobe = _disk((1024, 1024), 582, 512, 22) & (~self.early_mask) & (~j_ext)
        l_mask = (self.early_mask & (~bite)) | j_ext | g_lobe
        j_mask = self.early_mask | j_ext
        res = reverse_localization_masks(self.early_mask, l_mask, j_mask)
        self.assertIsNotNone(res)
        persistent, observed, novel = res
        self.assertGreater(int(novel.sum()), 0)
        self.assertEqual(int((persistent & ~observed).sum()), int((self.early_mask & ~l_mask).sum()))

    def test_dual_remeasure_unchanged_and_reverse_branch(self):
        # Unchanged case
        tracker_same = StubTracker(
            box_fn=lambda x, y, box: (self.early_mask.copy(), self.early_mask.copy()),
            mask_fn=lambda x, y, m: m.copy(),
        )
        out = dual_remeasure(tracker_same, self.img_early, self.img_early, (452, 452, 572, 572))
        self.assertTrue(out["valid"])
        self.assertAlmostEqual(out["area_ratio"], 1.0, places=3)
        self.assertEqual(out["persistent_only_pixels"], 0)

        # Consistent shrinkage triggering reverse localization
        shrunk = _disk((1024, 1024), 512, 512, 50)
        ys, xs = np.ogrid[:1024, :1024]
        bite = (xs < 460) & (np.abs(ys - 512) < 25)
        j_ext = (xs >= 570) & (xs < 582) & (np.abs(ys - 512) < 16)
        g_lobe = _disk((1024, 1024), 582, 512, 22) & (~self.early_mask) & (~j_ext)
        l_mask = (self.early_mask & (~bite)) | j_ext | g_lobe
        j_mask = self.early_mask | j_ext
        call_log = {"n": 0}

        def box_rev(x, y, box):
            call_log["n"] += 1
            if call_log["n"] == 1:
                return self.early_mask.copy(), shrunk.copy()
            return l_mask.copy(), j_mask.copy()

        tracker_rev = StubTracker(box_fn=box_rev, mask_fn=lambda x, y, m: shrunk.copy())
        out_rev = dual_remeasure(tracker_rev, self.img_early, self.img_early, (452, 452, 572, 572))
        self.assertTrue(out_rev["valid"])
        self.assertEqual(out_rev["diagnostics"]["branch"], "reverse_localized")
        self.assertTrue(out_rev["supported"])
        self.assertGreater(out_rev["area_ratio"], 1.0)


if __name__ == "__main__":
    unittest.main()
