"""The two networks: RoMa v2 registers the photos, SAM 2.1 outlines the defect.

Both download their weights at the first use. PyTorch is loaded only when a model is created.
"""

import cv2
import numpy as np

from .core import L, N, window


def _rgb(im):
    return cv2.cvtColor(im, cv2.COLOR_BGR2RGB)


class Matcher:
    """RoMa v2, setting "precise". It takes a card when one is visible."""

    def __init__(self):
        import torch
        from romav2 import RoMaV2

        self.t, self.net = torch, RoMaV2(RoMaV2.Cfg(setting="precise", compile=False))

    def _at(self, warp, conf, pts, sa, sb):
        """Warp in [-1, 1] and certainty at pixels pts of a picture of shape sa.

        Returns pixels of the other picture, of shape sb, and the certainty there.
        """
        t = self.t
        g = 2 * (np.asarray(pts) + 0.5) / (sa[1], sa[0]) - 1
        g = t.tensor(g[None, None], dtype=t.float32, device=warp.device)

        def sample(v):
            v = t.nn.functional.grid_sample(
                v[None].float(), g, align_corners=False, padding_mode="border"
            )
            return v[0, :, 0].T.cpu().numpy()

        to = (sample(warp.permute(2, 0, 1)) + 1) / 2 * (sb[1], sb[0]) - 0.5
        return to, sample(conf.reshape(1, *warp.shape[:2]))[:, 0]

    def __call__(self, A, B, box):
        """Windows around the defect in A and B, and the warps with certainty between them."""
        c = [(box[0] + box[2]) / 2, (box[1] + box[3]) / 2]
        p = self.net.match(_rgb(A), _rgb(B))
        q, _ = self._at(p["warp_AB"][0], p["overlap_AB"][0], [c], A.shape, B.shape)
        w = max(1024, 4 * max(box[2] - box[0], box[3] - box[1]))
        wa, wb = window(A.shape, c, w), window(B.shape, q[0], w)
        a, b = (im[y : y + s, x : x + s] for im, (x, y, s) in ((A, wa), (B, wb)))
        p = self.net.match(_rgb(a), _rgb(b))
        d = dict(win_a=wa, win_b=wb)
        for k, n, m, o in (("ab", "AB", a, b), ("ba", "BA", b, a)):
            g = np.stack(np.meshgrid(*[np.linspace(0, len(m) - 1, L)] * 2), -1).reshape(-1, 2)
            to, z = self._at(p[f"warp_{n}"][0], p[f"overlap_{n}"][0], g, m.shape, o.shape)
            d[k], d[f"{k}_cert"] = np.float32(to.reshape(L, L, 2)), np.float32(z.reshape(L, L))
        return d

    def encoder(self):
        """Return the frozen visual backbone used for optional excess-extrapolation checks."""
        return self.net.f.eval()


class Tracker:
    """SAM 2.1 (hiera-large): outline from a box in the first picture, carried into the next."""

    def __init__(self, device=None):
        import torch
        from transformers import Sam2VideoModel, Sam2VideoProcessor

        name = "facebook/sam2.1-hiera-large"
        self.t, self.dev = torch, device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.m = Sam2VideoModel.from_pretrained(name).eval().to(self.dev)
        self.p = Sam2VideoProcessor.from_pretrained(name)

    def __call__(self, frames, box):
        """Masks of the defect in the N x N pictures; the later ones come from the first."""
        with self.t.inference_mode():
            s = self.p.init_video_session(
                video=[_rgb(f) for f in frames],
                inference_device=self.dev,
                dtype=self.t.float32,
            )
            self.p.add_inputs_to_inference_session(
                s, frame_idx=0, obj_ids=1, input_boxes=[[[float(v) for v in box]]]
            )
            first = self.m(inference_session=s, frame_idx=0)
            later = [r for r in self.m.propagate_in_video_iterator(s) if r.frame_idx > 0]
            return [self._mask(r.pred_masks) for r in [first, *later]]

    def predict_box(self, frame_early_bgr, frame_late_bgr, box_xyxy):
        """Outline the defect in frame_early_bgr from a box prompt and propagate to frame_late_bgr."""
        early, late = self([frame_early_bgr, frame_late_bgr], box_xyxy)
        return early, late

    def predict_mask(self, frame_early_bgr, frame_late_bgr, mask_early):
        """Propagate a binary mask prompt on frame_early_bgr into frame_late_bgr."""
        mask_u8 = np.asarray(mask_early, dtype=np.uint8)
        with self.t.inference_mode():
            s = self.p.init_video_session(
                video=[_rgb(frame_early_bgr), _rgb(frame_late_bgr)],
                inference_device=self.dev,
                dtype=self.t.float32,
            )
            self.p.add_inputs_to_inference_session(
                s, frame_idx=0, obj_ids=1, input_masks=[mask_u8]
            )
            _ = self.m(inference_session=s, frame_idx=0)
            later = [r for r in self.m.propagate_in_video_iterator(s) if r.frame_idx > 0]
            if not later:
                return np.zeros(mask_u8.shape, dtype=bool)
            return self._mask(later[0].pred_masks)

    def _mask(self, logits):
        size = [[N, N]]
        m = self.p.post_process_masks([logits], original_sizes=size, binarize=False)[0][0, 0]
        return (m > 0).cpu().numpy()
