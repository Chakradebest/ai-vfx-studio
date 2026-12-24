"""SAM 2.1 through Hugging Face transformers: clicks, suggestions and video propagation."""

from __future__ import annotations

import cv2
import numpy as np

from studio.compositing.matte import clean
from studio.gpu.models import MODELS, require

SIDE = 1024


class SamEngine:
    side = SIDE

    def __init__(self, model_id: str = "sam2.1-small", device: str = "auto"):
        import torch
        self.id, self.title = model_id, MODELS[model_id].title
        self.path = str(require(model_id))
        self.t = torch
        self.dev = torch.device("cuda" if device != "cpu" and torch.cuda.is_available() else "cpu")
        self._image = self._video = None
        self._embed_key = None

    # --- helpers -----------------------------------------------------------
    def _pixels(self, rgb: np.ndarray):
        t = self.t
        x = t.from_numpy(np.ascontiguousarray(rgb)).to(self.dev).permute(2, 0, 1)[None].float() / 255
        x = t.nn.functional.interpolate(x, (SIDE, SIDE), mode="bilinear", align_corners=False, antialias=True)
        mean = t.tensor([0.485, 0.456, 0.406], device=self.dev)[None, :, None, None]
        std = t.tensor([0.229, 0.224, 0.225], device=self.dev)[None, :, None, None]
        return (x - mean) / std

    def _amp(self):
        return self.t.autocast(self.dev.type, dtype=self.t.bfloat16, enabled=self.dev.type == "cuda")

    def _to_mask(self, logits, size) -> np.ndarray:
        up = self.t.nn.functional.interpolate(logits.float()[None, None], size, mode="bilinear", align_corners=False)[0, 0]
        return clean(((up > 0).byte() * 255).cpu().numpy())

    def _image_model(self):
        if self._image is None:
            from transformers import Sam2Model
            self._image = Sam2Model.from_pretrained(self.path, local_files_only=True).to(self.dev).eval()
        return self._image

    def _embed(self, rgb: np.ndarray):
        key = hash(rgb[::16, ::16].tobytes())
        if key != self._embed_key:
            self._embeds = self._image_model().get_image_embeddings(self._pixels(rgb))
            self._embed_key = key
        return self._embeds

    # --- selection ---------------------------------------------------------
    def predict(self, rgb: np.ndarray, points: list, box: list | None) -> np.ndarray:
        t = self.t
        with t.inference_mode(), self._amp():
            emb = self._embed(rgb)
            kw = {}
            if points:
                kw["input_points"] = t.tensor([[[[p[0] * SIDE, p[1] * SIDE] for p in points]]], device=self.dev, dtype=t.float32)
                kw["input_labels"] = t.tensor([[[int(p[2]) for p in points]]], device=self.dev)
            if box:
                kw["input_boxes"] = t.tensor([[[v * SIDE for v in box]]], device=self.dev, dtype=t.float32)
            single = len(points) + (2 if box else 0) > 1
            o = self._image_model()(image_embeddings=emb, multimask_output=not single, **kw)
            j = int(o.iou_scores[0, 0].float().argmax())
            return self._to_mask(o.pred_masks[0, 0, j], rgb.shape[:2])

    def suggest(self, rgb: np.ndarray, grid: int = 14, limit: int = 24) -> list[dict]:
        """Segment around a grid of points and keep confident, stable, distinct regions."""
        t = self.t
        g = (np.arange(grid) + 0.5) / grid * SIDE
        pts = np.stack(np.meshgrid(g, g), -1).reshape(-1, 2)
        cand = []
        with t.inference_mode(), self._amp():
            emb = self._embed(rgb)
            for k in range(0, len(pts), 49):
                p = t.tensor(pts[k:k + 49], device=self.dev, dtype=t.float32)[None, :, None]
                o = self._image_model()(image_embeddings=emb, input_points=p, multimask_output=True,
                                        input_labels=t.ones(1, p.shape[1], 1, dtype=t.int32, device=self.dev))
                m, s = o.pred_masks[0].flatten(0, 1).float(), o.iou_scores[0].flatten().float()
                stab = (m > 1).sum((1, 2)) / (m > -1).sum((1, 2)).clamp_min(1)
                area = (m > 0).float().mean((1, 2))
                ok = (s > 0.8) & (stab > 0.88) & (area > 0.003) & (area < 0.75)
                cand += [(float(a), b) for a, b in zip(s[ok], m[ok])]
            cand.sort(key=lambda c: -c[0])
            kept, out = [], []
            for s, m in cand:
                b = m > 0
                if any(float((b & o).sum()) / float((b | o).sum()) > 0.65 for o in kept):
                    continue
                kept.append(b)
                full = self._to_mask(m, rgb.shape[:2])
                ys, xs = np.nonzero(full)
                if not len(xs):
                    continue
                out.append({"score": round(s, 3), "area": float((full > 0).mean()), "mask": full,
                            "box": [int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max())]})
                if len(out) >= limit:
                    break
        return sorted(out, key=lambda d: -d["area"])

    # --- video -------------------------------------------------------------
    def start(self, keys: dict[int, tuple[np.ndarray, np.ndarray]]) -> None:
        """Condition on every approved frame: {frame: (rgb, mask)}."""
        from transformers import Sam2VideoInferenceSession, Sam2VideoModel
        t = self.t
        if self._video is None:
            self._video = Sam2VideoModel.from_pretrained(self.path, local_files_only=True).to(self.dev).eval()
        self.s = Sam2VideoInferenceSession(inference_device=self.dev, inference_state_device=self.dev,
                                           video_storage_device=self.dev, dtype=t.float32)
        with t.inference_mode(), self._amp():
            for f, (rgb, mask) in keys.items():
                self.s.video_height, self.s.video_width = rgb.shape[:2]
                o = self.s.obj_id_to_idx(1)
                m = t.from_numpy(cv2.resize(mask, (SIDE, SIDE), interpolation=cv2.INTER_AREA)).float()[None, None]
                self.s.add_mask_inputs(o, f, (m > 127).float())
                self.s.obj_with_new_inputs = [1]
                self._video(inference_session=self.s, frame=self._pixels(rgb), frame_idx=f)
        self.s.processed_frames.clear()

    def seed(self, rgb: np.ndarray, mask: np.ndarray) -> None:
        """Key frames were already given to start()."""

    def step(self, frame: int, rgb: np.ndarray, reverse: bool) -> np.ndarray:
        t = self.t
        with t.inference_mode(), self._amp():
            o = self._video(inference_session=self.s, frame=self._pixels(rgb), frame_idx=frame, reverse=reverse)
            m = self._to_mask(o.pred_masks[0, 0], rgb.shape[:2])
        # The model looks back at most 16 frames, so older state can go. Memory stays flat on long clips.
        self.s.processed_frames.clear()
        for d in (self.s.output_dict_per_obj[0]["non_cond_frame_outputs"], self.s.frames_tracked_per_obj[0]):
            for f in [f for f in d if abs(f - frame) > 40 * self.stride]:
                del d[f]
        return m

    stride = 1
