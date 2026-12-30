"""CPU-only demonstration of dual-view re-measurement, conformal holdout, and pixel bounds."""

from fractions import Fraction
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from defect_growth import (
    calibrate_holdout,
    candidate_union_deficit,
    classify_alarm,
    dual_remeasure,
    persistence_sensitivity,
)


def _disk(cx: int, cy: int, r: int) -> np.ndarray:
    yy, xx = np.ogrid[:1024, :1024]
    return (xx - cx) ** 2 + (yy - cy) ** 2 <= r * r


class DemoTracker:
    """Minimal stub tracker returning synthetic masks without GPU weights."""

    def __init__(
        self,
        early: np.ndarray,
        forward_late: np.ndarray,
        rev_late: np.ndarray | None = None,
        rev_back: np.ndarray | None = None,
    ):
        self.early = early
        self.forward_late = forward_late
        self.rev_late = rev_late
        self.rev_back = rev_back if rev_back is not None else early
        self.calls = 0

    def predict_box(self, first_bgr, last_bgr, box_xyxy):
        self.calls += 1
        if self.calls == 1 or self.rev_late is None:
            return self.early.copy(), self.forward_late.copy()
        return self.rev_late.copy(), self.rev_back.copy()

    def predict_mask(self, first_bgr, last_bgr, mask_early):
        return self.forward_late.copy()


def main() -> None:
    rng = np.random.default_rng(0)
    early_mask = _disk(512, 512, 60)
    shrunk_mask = _disk(512, 512, 50)
    ys, xs = np.ogrid[:1024, :1024]
    bite = (xs < 460) & (np.abs(ys - 512) < 25)
    j_ext = (xs >= 570) & (xs < 582) & (np.abs(ys - 512) < 16)
    g_lobe = _disk(582, 512, 22) & (~early_mask) & (~j_ext)
    reverse_mask = (early_mask & (~bite)) | j_ext | g_lobe
    reverse_back = early_mask | j_ext

    img_a = rng.integers(120, 145, size=(1024, 1024, 3), dtype=np.uint8)
    img_a[early_mask] = rng.integers(30, 60, size=(int(early_mask.sum()), 3), dtype=np.uint8)
    img_b = img_a.copy()

    tracker = DemoTracker(early_mask, shrunk_mask, reverse_mask, reverse_back)
    res = dual_remeasure(tracker, img_a, img_b, (452, 452, 572, 572))
    print(
        f"dual_remeasure: branch={res['diagnostics']['branch']}, "
        f"ratio={res['area_ratio']:.3f}, supported={res['supported']}, "
        f"persistent_only={res['persistent_only_pixels']} px"
    )

    # Conformal photo-disjoint calibration example
    records = [
        {"id": f"loc_{i}", "photo_a": f"p{i}", "photo_b": f"p{i+1}" if i < 2 else f"q{i}", "ratio": 1.03 + 0.015 * i}
        for i in range(16)
    ]
    cals = calibrate_holdout(records, mode="photo_disjoint")
    print(
        f"calibration (loc_0, photo_disjoint): pool={cals[0]['pool_size']}, "
        f"limit={cals[0]['limit_percent']:.1f}%, "
        f"status={classify_alarm(res['area_ratio'], cals[0]['limit_ratio'], res['supported'])}"
    )

    # Exact pixel-bound and persistence sensitivity check (paper Section 4.5 example)
    q = Fraction(17695, 16564)
    sens = persistence_sensitivity(5908, q, observed_overlap=6072, unseen_early=350)
    ub = candidate_union_deficit(5908, q, [early_mask])
    print(
        f"persistence_sensitivity: N*={sens.min_late_area}, regime={sens.regime}, "
        f"required_retained={sens.required_retained}/{sens.unseen_area} px; "
        f"toy union deficit={ub.deficit} px"
    )


if __name__ == "__main__":
    main()
