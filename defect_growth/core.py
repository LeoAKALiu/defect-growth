"""Growth of one defect between two photographs: two photos and one box in, no camera pose.

1. The matcher registers the photos: whole photos first, then a window around the defect in each.
2. The photo that shows the defect at the coarser scale is the common frame. The other photo is
   resampled into it.
3. The tracker outlines the defect of photo A once, from the box, and carries that outline into B.
4. change = ln(area in B / area in A).

No measurement is given when the matcher does not hold the two places for the same surface
(median certainty over the box below 0.5).
"""

import cv2
import numpy as np

N = 1024  # side of the pictures given to the tracker, px
L = 129  # points per side of the lattice on which a warp is stored


def window(shape, c, w):
    """Corner and side (x, y, w) of a square of w px around c, kept inside a photo of that shape."""
    w = int(min(w, *shape[:2]))
    corner = (int(np.clip(round(v - w / 2), 0, n - w)) for v, n in zip(c, (shape[1], shape[0])))
    return np.array([*corner, w])


class Warp:
    """Dense map from window `src` of one photo to window `dst` of the other, on an L x L lattice.

    `field` holds pixels inside dst, `cert` the certainty of the matcher at each lattice point.
    """

    def __init__(self, field, cert, src, dst):
        self.f, self.c, self.src, self.dst = np.float32(field), np.float32(cert), src, dst

    def _lattice(self, p):
        return (np.float64(p) - self.src[:2]) * (L - 1) / (self.src[2] - 1)

    def __call__(self, p):
        q = self._lattice(p)
        ok = ((q >= 0) & (q <= L - 1)).all(1)
        x, y = np.float32(q[:, :1]), np.float32(q[:, 1:])
        out = cv2.remap(self.f, x, y, cv2.INTER_LINEAR)[:, 0].astype(float) + self.dst[:2]
        if not ok.all():  # outside the matched window: follow the homography of the whole field
            i = np.linspace(0, L - 1, 9).round().astype(int)
            g = np.stack(np.meshgrid(i, i), -1).reshape(-1, 2)
            here = g * (self.src[2] - 1) / (L - 1) + self.src[:2]
            there = self.f[g[:, 1], g[:, 0]] + self.dst[:2]
            M = cv2.findHomography(here, there, cv2.RANSAC, 5)[0]
            if M is None:
                raise ValueError("the match cannot be continued beyond the matched window")
            out[~ok] = cv2.perspectiveTransform(np.float64(p)[~ok].reshape(-1, 1, 2), M)[:, 0]
        return out

    def scale(self, box):
        """Pixels of the other photo per pixel of this one, median over the box."""
        p, h = _grid(box), (self.src[2] - 1) / (L - 1)
        dx, dy = (self(p + d) - self(p - d) for d in ([h, 0], [0, h]))
        det = np.abs(dx[:, 0] * dy[:, 1] - dx[:, 1] * dy[:, 0])
        return float(np.sqrt(np.median(det)) / (2 * h))

    def certainty(self, box):
        """Median certainty over the box: the probability that both photos show the same surface."""
        q = np.clip(np.round(self._lattice(_grid(box))), 0, L - 1).astype(int)
        return float(np.median(self.c[q[:, 1], q[:, 0]]))


def _grid(box):
    x, y = np.meshgrid(np.linspace(box[0], box[2], 9), np.linspace(box[1], box[3], 9))
    return np.c_[x.ravel(), y.ravel()]


def rim(b):
    """Points along the sides of box (x0, y0, x1, y1)."""
    t = np.linspace(0, 1, 9)[:, None]
    c = np.array([[b[0], b[1]], [b[2], b[1]], [b[2], b[3]], [b[0], b[3]]], float)
    return np.vstack([p + t * (q - p) for p, q in zip(c, np.roll(c, -1, 0))])


def resample(im, to_px):
    """N x N picture whose pixel (i, j) shows the photo at to_px[i, j].

    The photo is smoothed first where it is much finer than the picture.
    """
    to_px = np.float32(to_px)
    step = np.median(np.hypot(*np.moveaxis(np.diff(to_px, axis=1), -1, 0)))
    lo, hi = to_px.reshape(-1, 2).min(0), to_px.reshape(-1, 2).max(0)
    x0, y0 = np.maximum(np.floor(lo).astype(int) - 8, 0)
    x1, y1 = np.ceil(hi).astype(int) + 8
    w = im[y0 : max(y1, y0 + 2), x0 : max(x1, x0 + 2)]
    if w.size == 0:
        return np.zeros((N, N, 3), np.uint8)
    w = cv2.GaussianBlur(w, (0, 0), 0.5 * step) if step > 1.3 else w
    x, y = to_px[..., 0] - np.float32(x0), to_px[..., 1] - np.float32(y0)
    return cv2.remap(w, x, y, cv2.INTER_LINEAR)


def common_frame(A, B, box, ab, ba):
    """Both photos in the frame of the coarser one -> pictures of A and B, box in that frame."""
    in_a = ab.scale(box) >= 1  # B is finer: keep the frame of A
    p = rim(box) if in_a else ab(rim(box))
    b = np.r_[p.min(0), p.max(0)]
    side = max(200.0, 3 * max(b[2] - b[0], b[3] - b[1]))
    o = (b[:2] + b[2:]) / 2 - side / 2
    g = np.stack(np.meshgrid(*[np.linspace(0, N - 1, 49)] * 2), -1)
    xy = np.stack(np.meshgrid(*[np.arange(N, dtype=np.float32)] * 2), -1)
    own = xy * np.float32(side / N) + np.float32(o)
    m = (ab if in_a else ba)((g * side / N + o).reshape(-1, 2)).reshape(49, 49, 2)
    at = (xy[..., i] * np.float32(48 / (N - 1)) for i in (0, 1))
    other = cv2.remap(np.float32(m), *at, cv2.INTER_LINEAR)
    pa, pb = resample(A, own if in_a else other), resample(B, other if in_a else own)
    return pa, pb, (b - np.r_[o, o]) * N / side


def warps(d):
    """Output of the matcher -> warps A to B and B to A."""
    return (
        Warp(d["ab"], d["ab_cert"], d["win_a"], d["win_b"]),
        Warp(d["ba"], d["ba_cert"], d["win_b"], d["win_a"]),
    )


def read_photo(path):
    """BGR photo with its pixels as stored: the EXIF rotation is ignored, and so must the box."""
    data = np.fromfile(path, np.uint8)  # cv2.imread cannot open non-ASCII paths on Windows
    flags = cv2.IMREAD_COLOR | cv2.IMREAD_IGNORE_ORIENTATION
    im = cv2.imdecode(data, flags) if data.size else None
    if im is None:
        raise ValueError(f"not a readable photo: {path}")
    return im


def _bgr(im):
    if im.dtype != np.uint8:
        raise ValueError(f"a photo must have 8 bits per channel, not {im.dtype}")
    if im.ndim == 2 or im.shape[2] == 1:
        return cv2.cvtColor(im, cv2.COLOR_GRAY2BGR)
    return cv2.cvtColor(im, cv2.COLOR_BGRA2BGR) if im.shape[2] == 4 else im


def measure(A, B, box, matcher, tracker):
    """Change in area of the defect in `box` = (x0, y0, x1, y1), pixels of A, from photo A to B.

    Returns a dict. status is "measured", "refused" (the photos could not be registered there:
    no measurement, which is not "no growth") or "no_outline" (the defect has no outline in one
    photo: change is +inf or -inf and counts as an unbounded change). change = ln(area B / area A),
    percent = 100 * (exp(change) - 1), areas in pixels of the common frame.
    """
    A, B, box = _bgr(A), _bgr(B), tuple(float(v) for v in box)
    x0, y0, x1, y1 = box
    over = max(x0, 0) < min(x1, A.shape[1]) and max(y0, 0) < min(y1, A.shape[0])
    if not (np.isfinite(box).all() and over):
        raise ValueError(f"box {box} is not (x0, y0, x1, y1) on the first photo")
    ab, ba = warps(matcher(A, B, box))
    keys = ("change", "percent", "certainty", "scale", "area_a", "area_b")
    out = dict(status="refused", **dict.fromkeys(keys))
    out["certainty"] = ab.certainty(box)
    # Both tests are written so that NaN is refused too
    if not (out["certainty"] >= 0.5 and np.isfinite(ab.f).all() and np.isfinite(ba.f).all()):
        return out
    scale = ab.scale(box)
    if not 0 < scale < np.inf:
        return out
    out["scale"] = scale
    a, b, bx = common_frame(A, B, box, ab, ba)
    na, nb = out["area_a"], out["area_b"] = [int(m.sum()) for m in tracker([a, b], bx)]
    if na and nb:
        z = float(np.log(nb / na))
        out.update(status="measured", change=z, percent=float(100 * np.expm1(z)))
    else:
        out.update(status="no_outline", change=-np.inf if na else np.inf)
    return out


def level(null, alpha=0.05):
    """Alarm level on the change from the false changes `null` of repeat pairs, where nothing grew.

    A new change above it is reported as growth. It is the 1 - 2 alpha quantile of |null| with the
    finite-sample rank of split conformal prediction: false growth alarms stay at 2 alpha or below,
    and at alpha or below if unchanged defects look grown as often as shrunken. alpha = 0.05 needs
    9 pairs; with fewer the level is infinite.
    """
    v = np.sort(np.abs(np.asarray(null, float)))
    if np.isnan(v).any():
        raise ValueError("a repeat change is NaN")
    k = int(np.ceil((len(v) + 1) * (1 - 2 * alpha) - 1e-9))
    return float(v[k - 1]) if k <= len(v) else np.inf
