import math
import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import cv2
import numpy as np

from defect_growth import level, measure, read_photo
from defect_growth.core import L, Warp, resample

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "examples"))
from synthetic import BOX, DrawnMatcher, DrawnTracker, H, draw  # noqa: E402

FINER, COARSER = H, np.diag([0.6, 0.6, 1.0]) @ H
SIZE = {id(FINER): (2200, 1700), id(COARSER): (1300, 1000)}


def run(M=H, growth=1.0, box=BOX, certainty=1.0, first=None, second=None):
    A = draw() if first is None else first
    B = draw(growth, M, SIZE[id(M)]) if second is None else second
    return measure(A, B, box, DrawnMatcher(M, certainty), DrawnTracker())


class MeasureTests(unittest.TestCase):
    def test_change_in_both_frames(self):
        for M, finer in ((FINER, True), (COARSER, False)):
            for growth in (1.0, 1.5):
                m = run(M, growth)
                self.assertEqual((m["status"], m["scale"] >= 1), ("measured", finer))
                self.assertAlmostEqual(m["change"], math.log(growth), delta=0.02)
                self.assertAlmostEqual(m["percent"], 100 * (math.exp(m["change"]) - 1))

    def test_refused(self):
        for certainty in (0.49, math.nan):
            m = run(certainty=certainty)
            self.assertEqual((m["status"], m["change"], m["percent"]), ("refused", None, None))
        self.assertEqual(run(certainty=0.5)["status"], "measured")

        def broken(A, B, box):
            d = DrawnMatcher(H)(A, B, box)
            d["ba"][3, 4] = math.nan
            return d

        self.assertEqual(measure(draw(), draw(), BOX, broken, DrawnTracker())["status"], "refused")

    def test_missing_outline(self):
        bare = np.full((1200, 1600, 3), 150, np.uint8)
        gone = np.full((1700, 2200, 3), 150, np.uint8)
        cases = ((None, gone, -math.inf), (bare, None, math.inf), (bare, gone, math.inf))
        for first, second, change in cases:
            m = run(first=first, second=second)
            self.assertEqual((m["status"], m["change"]), ("no_outline", change))
            self.assertIsNone(m["percent"])

    def test_box_on_the_border_and_small_second_photo(self):
        A = np.full((900, 1500, 3), 150, np.uint8)
        cv2.rectangle(A, (0, 0), (119, 79), (35, 70, 150), -1)  # 120 x 80 px
        M = np.diag([0.5, 0.5, 1.0])
        B = cv2.warpPerspective(A, M, (750, 450))
        m = measure(A, B, (0, 0, 120, 80), DrawnMatcher(M), DrawnTracker())
        self.assertEqual(m["status"], "measured")
        self.assertAlmostEqual(m["change"], 0, delta=0.02)

    def test_grey_and_four_channels(self):
        rust = run()
        self.assertEqual(run(first=cv2.cvtColor(draw(), cv2.COLOR_BGR2BGRA)), rust)
        self.assertEqual(run(first=draw()[..., 0])["status"], "no_outline")
        with self.assertRaises(ValueError):
            run(first=draw().astype(np.uint16))

    def test_bad_box(self):
        bad = ((5, 5, 5, 9), (9, 5, 5, 9), (1700, 5, 1800, 9), (0, 0, math.nan, 9), (1, 2, 3))
        for box in bad:
            with self.assertRaises(ValueError):
                run(box=box)

    def test_warp_scale_and_coordinates(self):
        g = np.stack(np.meshgrid(*[np.linspace(0, 1023, L)] * 2), -1)
        src, dst = np.array([100, 50, 1024]), np.array([10, 20, 600])
        w = Warp(g * 0.5 + [3, 4], np.ones((L, L)), src, dst)
        # The second point lies outside the matched window
        self.assertTrue(np.allclose(w([[300, 250], [90, 40]]), [[113, 124], [8, 19]], atol=0.05))
        self.assertAlmostEqual(w.scale([200, 200, 300, 260]), 0.5, places=3)

    def test_place_outside_the_photo_is_black(self):
        far = np.full((1024, 1024, 2), 5000.0) + np.arange(1024)[:, None]
        self.assertFalse(resample(draw(), far).any())


class LevelTests(unittest.TestCase):
    def test_rank(self):
        self.assertEqual(level(range(1, 10)), 9)
        self.assertEqual(level(range(1, 9)), math.inf)
        self.assertEqual(level(range(-19, 0)), 18)
        self.assertEqual(level([]), math.inf)
        self.assertEqual(level([*range(1, 19), -math.inf]), 18)
        with self.assertRaises(ValueError):
            level([math.nan] * 9)


class PhotoTests(unittest.TestCase):
    def test_pixels_as_stored(self):
        jpeg = cv2.imencode(".jpg", np.zeros((40, 60, 3), np.uint8))[1].tobytes()
        # EXIF block that asks a viewer to turn the photo by 90 degrees
        tiff = b"MM\0*\0\0\0\x08\0\x01\x01\x12\0\x03\0\0\0\x01\0\x06\0\0\0\0\0\0"
        exif = b"\xff\xe1" + (len(tiff) + 8).to_bytes(2, "big") + b"Exif\0\0" + tiff
        with TemporaryDirectory() as folder:
            path = Path(folder, "照片.jpg")
            path.write_bytes(jpeg[:2] + exif + jpeg[2:])
            turned = cv2.imdecode(np.fromfile(path, np.uint8), cv2.IMREAD_COLOR)
            self.assertEqual(turned.shape, (60, 40, 3))
            self.assertEqual(read_photo(path).shape, (40, 60, 3))
            for content in (b"", b"not a photo"):
                path.write_bytes(content)
                with self.assertRaises(ValueError):
                    read_photo(path)


if __name__ == "__main__":
    unittest.main()
