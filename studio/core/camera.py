"""Camera model shared by the solver, the viewers and the exporters.

Pixel convention: the top-left corner of the image is (0, 0), the center of the
first pixel is (0.5, 0.5). x points right and y points down.

Distortion is the Brown model on normalized coordinates (x = X/Z, y = Y/Z):
    r2 = x*x + y*y
    xd = x*(1 + k1*r2 + k2*r2**2) + 2*p1*x*y + p2*(r2 + 2*x*x)
    yd = y*(1 + k1*r2 + k2*r2**2) + p1*(r2 + 2*y*y) + 2*p2*x*y
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, replace

import numpy as np


@dataclass(frozen=True)
class Intrinsics:
    width: int
    height: int
    fx: float
    fy: float
    cx: float
    cy: float
    k1: float = 0.0
    k2: float = 0.0
    p1: float = 0.0
    p2: float = 0.0

    @classmethod
    def simple(cls, width: int, height: int, f: float, **kw) -> Intrinsics:
        return cls(width, height, f, f, width / 2, height / 2, **kw)

    @classmethod
    def from_dict(cls, d: dict) -> Intrinsics:
        return cls(**{k: d[k] for k in cls.__dataclass_fields__ if k in d})

    def to_dict(self) -> dict:
        return asdict(self)

    @property
    def K(self) -> np.ndarray:
        return np.array([[self.fx, 0, self.cx], [0, self.fy, self.cy], [0, 0, 1.0]])

    @property
    def dist(self) -> np.ndarray:
        return np.array([self.k1, self.k2, self.p1, self.p2])

    @property
    def has_distortion(self) -> bool:
        return bool(np.any(self.dist != 0))

    def pinhole(self) -> Intrinsics:
        return replace(self, k1=0.0, k2=0.0, p1=0.0, p2=0.0)

    def scaled(self, width: int, height: int) -> Intrinsics:
        sx, sy = width / self.width, height / self.height
        return replace(self, width=width, height=height, fx=self.fx * sx, fy=self.fy * sy,
                       cx=self.cx * sx, cy=self.cy * sy)

    def fov_x_deg(self) -> float:
        return float(np.degrees(np.arctan2(self.cx, self.fx) + np.arctan2(self.width - self.cx, self.fx)))

    # --- mapping -----------------------------------------------------------
    def distort_normalized(self, xy: np.ndarray) -> np.ndarray:
        x, y = xy[..., 0], xy[..., 1]
        r2 = x * x + y * y
        rad = 1 + r2 * (self.k1 + r2 * self.k2)
        return np.stack([x * rad + 2 * self.p1 * x * y + self.p2 * (r2 + 2 * x * x),
                         y * rad + self.p1 * (r2 + 2 * y * y) + 2 * self.p2 * x * y], -1)

    def undistort_normalized(self, xyd: np.ndarray, iterations: int = 25) -> np.ndarray:
        if not self.has_distortion:
            return np.asarray(xyd, float)
        xy = np.array(xyd, float)
        for _ in range(iterations):  # Newton with a numeric 2x2 Jacobian
            f = self.distort_normalized(xy) - xyd
            e = 1e-6
            jx = (self.distort_normalized(xy + [e, 0]) - self.distort_normalized(xy - [e, 0])) / (2 * e)
            jy = (self.distort_normalized(xy + [0, e]) - self.distort_normalized(xy - [0, e])) / (2 * e)
            det = jx[..., 0] * jy[..., 1] - jy[..., 0] * jx[..., 1]
            det = np.where(np.abs(det) < 1e-9, 1e-9, det)
            step = np.stack([(jy[..., 1] * f[..., 0] - jy[..., 0] * f[..., 1]) / det,
                             (-jx[..., 1] * f[..., 0] + jx[..., 0] * f[..., 1]) / det], -1)
            xy -= np.clip(step, -0.5, 0.5)
            if np.max(np.abs(step), initial=0) < 1e-12:
                break
        return xy

    def normalized_to_pixel(self, xy: np.ndarray) -> np.ndarray:
        return xy * [self.fx, self.fy] + [self.cx, self.cy]

    def pixel_to_normalized(self, uv: np.ndarray) -> np.ndarray:
        return (np.asarray(uv, float) - [self.cx, self.cy]) / [self.fx, self.fy]

    def project_camera(self, pc: np.ndarray) -> np.ndarray:
        """Points in CV camera axes to pixels. Points at or behind the camera give NaN."""
        z = pc[..., 2:3]
        with np.errstate(divide="ignore", invalid="ignore"):
            xy = np.where(z > 1e-9, pc[..., :2] / z, np.nan)
        limit = self._fold()
        if limit:
            with np.errstate(invalid="ignore"):
                xy = np.where((xy**2).sum(-1, keepdims=True) < limit, xy, np.nan)
        return self.normalized_to_pixel(self.distort_normalized(xy))

    def _fold(self) -> float | None:
        """Squared radius where the lens formula turns back. Farther out it would put points that are not in view into the picture."""
        roots = np.roots([5 * self.k2, 3 * self.k1, 1.0]) if self.k2 else np.array([-1 / (3 * self.k1)]) if self.k1 else np.zeros(0)
        real = [float(r.real) for r in roots if abs(r.imag) < 1e-12 and r.real > 0]
        return min(real) if real else None

    def project(self, r_wc: np.ndarray, t_wc: np.ndarray, x: np.ndarray) -> np.ndarray:
        return self.project_camera(np.asarray(x) @ np.asarray(r_wc).T + t_wc)

    def undistort_pixels(self, uv: np.ndarray) -> np.ndarray:
        return self.normalized_to_pixel(self.undistort_normalized(self.pixel_to_normalized(uv)))

    def max_distortion_px(self) -> float:
        """Largest displacement between the distorted image border and its undistorted position."""
        if not self.has_distortion:
            return 0.0
        w, h = self.width, self.height
        t = np.linspace(0, 1, 9)
        edge = np.concatenate([np.stack([t * w, 0 * t], 1), np.stack([t * w, 0 * t + h], 1),
                               np.stack([0 * t, t * h], 1), np.stack([0 * t + w, t * h], 1)])
        return float(np.abs(self.undistort_pixels(edge) - edge).max())

    # --- image maps --------------------------------------------------------
    def _grid(self, w: int, h: int) -> np.ndarray:
        x, y = np.meshgrid(np.arange(w) + 0.5, np.arange(h) + 0.5)
        return np.stack([x, y], -1)

    def undistort_map(self, width: int | None = None, height: int | None = None):
        """OpenCV remap grids that turn the original image into the undistorted (pinhole) image."""
        k = self.scaled(width, height) if width else self
        n = k.pixel_to_normalized(k._grid(k.width, k.height))
        m = (k.normalized_to_pixel(k.distort_normalized(n)) - 0.5).astype(np.float32)
        return m[..., 0], m[..., 1]

    def redistort_map(self, width: int | None = None, height: int | None = None):
        """OpenCV remap grids that turn an undistorted render back into the original lens image."""
        k = self.scaled(width, height) if width else self
        m = (k.undistort_pixels(k._grid(k.width, k.height)) - 0.5).astype(np.float32)
        return m[..., 0], m[..., 1]


@dataclass(frozen=True)
class BlenderCamera:
    """Settings for a Blender camera with ``sensor_fit = 'HORIZONTAL'``."""

    lens_mm: float
    sensor_width_mm: float
    shift_x: float
    shift_y: float
    pixel_aspect_x: float
    pixel_aspect_y: float


def focal_mm_to_px(focal_mm: float, sensor_width_mm: float, width_px: int) -> float:
    return focal_mm * width_px / sensor_width_mm


def focal_px_to_mm(focal_px: float, sensor_width_mm: float, width_px: int) -> float:
    return focal_px * sensor_width_mm / width_px


def to_blender_camera(k: Intrinsics, sensor_width_mm: float = 36.0) -> BlenderCamera:
    # fx = lens/sensor * width; fy = fx * pixel_aspect_x / pixel_aspect_y
    ratio = k.fy / k.fx
    ax, ay = (ratio, 1.0) if ratio >= 1 else (1.0, 1.0 / ratio)
    return BlenderCamera(
        lens_mm=focal_px_to_mm(k.fx, sensor_width_mm, k.width),
        sensor_width_mm=sensor_width_mm,
        shift_x=-(k.cx - k.width / 2) / k.width,
        shift_y=(k.cy - k.height / 2) / k.width / ratio,
        pixel_aspect_x=ax,
        pixel_aspect_y=ay,
    )
