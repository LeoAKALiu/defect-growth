"""The method on two drawn pictures, so without any photograph.

By default stand-ins replace the two networks: the drawing knows how the pictures map onto each
other and which pixels are the defect. With --real the networks themselves run (weights are
downloaded at the first use).
"""

import argparse

import cv2
import numpy as np

from defect_growth import measure
from defect_growth.core import L, window

BOX = (680, 480, 920, 720)  # around the defect in the first picture
H = np.array([[1.25, 0.09, 60.0], [-0.07, 1.3, 40.0], [4e-6, -3e-6, 1.0]])  # first -> second


def draw(growth=1.0, H=np.eye(3), size=(1600, 1200)):
    """Concrete with a patch of rust whose area has grown by the factor `growth`, seen through H."""
    rng, grey = np.random.default_rng(0), np.full((1200, 1600), 150, np.float32)
    for blur in (1, 3, 9, 27):
        noise = cv2.GaussianBlur(rng.standard_normal(grey.shape, np.float32), (0, 0), blur)
        grey += 12 * noise / noise.std()
    im = cv2.cvtColor(np.uint8(np.clip(grey, 0, 255)), cv2.COLOR_GRAY2BGR)
    t = np.linspace(0, 2 * np.pi, 90, endpoint=False)
    r = np.sqrt(growth) * (100 + 9 * np.sin(3 * t) + 6 * np.cos(5 * t))
    patch = np.int32(np.c_[800 + r * np.cos(t), 600 + r * np.sin(t)].round())
    cv2.fillPoly(im, [patch], (35, 70, 150))
    return cv2.warpPerspective(im, H, size, borderMode=cv2.BORDER_REFLECT)


def through(H, p):
    return cv2.perspectiveTransform(np.float64(p).reshape(-1, 1, 2), H)[:, 0]


class DrawnMatcher:
    """Stands in for models.Matcher where the second picture is the first one seen through H."""

    def __init__(self, H, certainty=1.0):
        self.H, self.certainty = H, certainty

    def __call__(self, A, B, box):
        c = [[(box[0] + box[2]) / 2, (box[1] + box[3]) / 2]]
        w = max(1024, 4 * max(box[2] - box[0], box[3] - box[1]))
        wa, wb = window(A.shape, c[0], w), window(B.shape, through(self.H, c)[0], w)
        out = dict(win_a=wa, win_b=wb)
        for k, M, src, dst in (("ab", self.H, wa, wb), ("ba", np.linalg.inv(self.H), wb, wa)):
            x, y = (np.linspace(0, src[2] - 1, L) + o for o in src[:2])
            p = np.stack(np.meshgrid(x, y), -1)
            out[k] = np.float32(through(M, p) - dst[:2]).reshape(L, L, 2)
            out[f"{k}_cert"] = np.full((L, L), self.certainty, np.float32)
        return out


class DrawnTracker:
    """Stands in for models.Tracker: the defect is what is rust-coloured."""

    def __call__(self, frames, box):
        return [f[..., 2].astype(int) - f[..., 0] > 60 for f in frames]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--real", action="store_true", help="run RoMa v2 and SAM 2.1")
    if parser.parse_args().real:
        from defect_growth.models import Matcher, Tracker

        models = Matcher(), Tracker()
    else:
        models = DrawnMatcher(H), DrawnTracker()
    first = draw()
    for text, growth in (("same day", 1.0), ("grown by 50 %", 1.5)):
        m = measure(first, draw(growth, H, (2200, 1700)), BOX, *models)
        print(f"{text}: {m['status']}, certainty {m['certainty']:.2f}", end="")
        print("" if m["percent"] is None else f", change {m['percent']:+.1f} %")
