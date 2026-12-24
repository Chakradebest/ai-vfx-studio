"""Mask engine without AI: GrabCut for selection, dense optical flow for propagation.

Weaker than SAM on fine detail and occlusion, but it needs no download and runs on any machine.
"""

from __future__ import annotations

import cv2
import numpy as np

WORK = 640


class ClassicEngine:
    id = "classic"
    title = "Classic (no AI)"
    side = WORK

    def predict(self, rgb: np.ndarray, points: list, box: list | None) -> np.ndarray:
        """points are [x, y, label] and box is [x0, y0, x1, y1], both in 0..1. Returns uint8 0/255 at input size."""
        h0, w0 = rgb.shape[:2]
        s = min(1.0, WORK / max(h0, w0))
        img = cv2.resize(rgb, None, fx=s, fy=s, interpolation=cv2.INTER_AREA) if s < 1 else rgb
        h, w = img.shape[:2]
        gc = np.full((h, w), cv2.GC_PR_BGD, np.uint8)
        if box:
            x0, y0, x1, y1 = (int(round(v)) for v in (box[0] * w, box[1] * h, box[2] * w, box[3] * h))
            gc[:] = cv2.GC_BGD
            gc[max(0, y0):y1, max(0, x0):x1] = cv2.GC_PR_FGD
        r = max(4, w // 60)
        for x, y, lab in points:
            c = (int(x * w), int(y * h))
            if lab and not box:
                cv2.circle(gc, c, r * 8, cv2.GC_PR_FGD, -1)
        for x, y, lab in points:
            cv2.circle(gc, (int(x * w), int(y * h)), r, cv2.GC_FGD if lab else cv2.GC_BGD, -1)
        fg = np.isin(gc, (cv2.GC_FGD, cv2.GC_PR_FGD))
        if not fg.any() or fg.all():
            return np.zeros((h0, w0), np.uint8)
        cv2.grabCut(cv2.cvtColor(img, cv2.COLOR_RGB2BGR), gc, None, np.zeros((1, 65)), np.zeros((1, 65)), 5, cv2.GC_INIT_WITH_MASK)
        m = np.isin(gc, (cv2.GC_FGD, cv2.GC_PR_FGD)).astype(np.uint8) * 255
        if points:  # keep only the pieces the user pointed at
            _, lab_img = cv2.connectedComponents(m)
            want = {int(lab_img[min(h - 1, int(y * h)), min(w - 1, int(x * w))]) for x, y, lb in points if lb} - {0}
            if want:
                m = np.isin(lab_img, list(want)).astype(np.uint8) * 255
        m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
        return (cv2.resize(m, (w0, h0), interpolation=cv2.INTER_LINEAR) > 127).astype(np.uint8) * 255

    def start(self, keys: dict[int, tuple[np.ndarray, np.ndarray]]) -> None:
        self.flow = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM)
        self.state = None

    def _prep(self, rgb: np.ndarray):
        s = WORK / max(rgb.shape[:2])
        small = cv2.resize(rgb, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
        return small, cv2.cvtColor(small, cv2.COLOR_RGB2GRAY)

    def seed(self, rgb: np.ndarray, mask: np.ndarray) -> None:
        small, gray = self._prep(rgb)
        self.state = (gray, cv2.resize(mask, (gray.shape[1], gray.shape[0]), interpolation=cv2.INTER_AREA).astype(np.float32))

    def step(self, frame: int, rgb: np.ndarray, reverse: bool) -> np.ndarray:
        small, gray = self._prep(rgb)
        prev, m = self.state
        h, w = gray.shape
        f = self.flow.calc(gray, prev, None)
        gx, gy = np.meshgrid(np.arange(w, dtype=np.float32), np.arange(h, dtype=np.float32))
        warped = cv2.remap(m, gx + f[..., 0], gy + f[..., 1], cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        cv2.setRNGSeed(1)  # GrabCut starts from random clusters
        hard = (warped > 127).astype(np.uint8)
        if 200 < hard.sum() < 0.95 * h * w:  # snap the outline back to image edges so flow errors do not accumulate
            k = np.ones((7, 7), np.uint8)
            gc = np.where(cv2.erode(hard, k) > 0, cv2.GC_FGD, np.where(cv2.dilate(hard, k) > 0,
                          np.where(hard > 0, cv2.GC_PR_FGD, cv2.GC_PR_BGD), cv2.GC_BGD)).astype(np.uint8)
            x, y, bw, bh = cv2.boundingRect(cv2.dilate(hard, np.ones((31, 31), np.uint8)))
            sub = gc[y:y + bh, x:x + bw].copy()
            if (sub == cv2.GC_FGD).any() and (sub == cv2.GC_BGD).any():
                cv2.grabCut(cv2.cvtColor(small[y:y + bh, x:x + bw], cv2.COLOR_RGB2BGR), sub, None, np.zeros((1, 65)),
                            np.zeros((1, 65)), 1, cv2.GC_INIT_WITH_MASK)
                cut = np.isin(sub, (cv2.GC_FGD, cv2.GC_PR_FGD)).astype(np.float32) * 255
                warped[y:y + bh, x:x + bw] = 0.5 * warped[y:y + bh, x:x + bw] + 0.5 * cut
        self.state = (gray, warped)
        out = cv2.resize(warped, (rgb.shape[1], rgb.shape[0]), interpolation=cv2.INTER_LINEAR)
        return (out > 127).astype(np.uint8) * 255
