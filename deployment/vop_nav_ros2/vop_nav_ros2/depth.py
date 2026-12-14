"""CameraInfo-calibrated depth remapping for BPX VOP-Nav V2 (12x14 optical depth).

Matches source/envs/bpx/nav_env_cfg.py:
  height=12, width=14, focal_length=1.0,
  horizontal_aperture=1.8979291334297592,
  vertical_aperture=1.108618102905538,
  data_types=["distance_to_image_plane"],
  clamped to [0.12, 6.0], invalid/NaN/0 filled with 6.0.
"""

from __future__ import annotations

import cv2
import numpy as np


TARGET_WIDTH = 14
TARGET_HEIGHT = 12
HORIZONTAL_APERTURE = 1.8979291334297592
VERTICAL_APERTURE = 1.108618102905538
RANGE_MIN_M = 0.12
RANGE_MAX_M = 6.0

TARGET_K = np.array(
    [
        [TARGET_WIDTH / HORIZONTAL_APERTURE, 0.0, TARGET_WIDTH * 0.5],
        [0.0, TARGET_HEIGHT / VERTICAL_APERTURE, TARGET_HEIGHT * 0.5],
        [0.0, 0.0, 1.0],
    ],
    dtype=np.float64,
)


def depth_image_to_meters(image: np.ndarray, encoding: str) -> np.ndarray:
    enc = str(encoding).strip().upper()
    if enc in ("16UC1", "MONO16", "TYPE_16UC1"):
        return image.astype(np.float32) * 0.001
    if enc in ("32FC1", "TYPE_32FC1"):
        return image.astype(np.float32, copy=True)
    raise ValueError(f"unsupported depth encoding: {encoding}")


class VopDepthPreprocessor:
    """Remap rectified RealSense depth stream onto the 12x14 VOP-Nav pinhole grid."""

    def __init__(self, min_depth_m: float = RANGE_MIN_M, max_depth_m: float = RANGE_MAX_M):
        if not 0.0 < min_depth_m < max_depth_m:
            raise ValueError("invalid depth range")
        self.min_depth = float(min_depth_m)
        self.max_depth = float(max_depth_m)
        self.map_x: np.ndarray | None = None
        self.map_y: np.ndarray | None = None
        self.camera_key: tuple | None = None
        self.camera_error: str = "waiting for depth CameraInfo"
        self.map_builds: int = 0

    def update_camera_info(self, info) -> bool:
        try:
            k = np.asarray(info.k, dtype=np.float64).reshape(3, 3)
            p = np.asarray(info.p, dtype=np.float64).reshape(3, 4)
            width = int(info.width)
            height = int(info.height)
            frame_id = str(info.header.frame_id)
            if (
                not np.isfinite(k).all()
                or not np.isfinite(p).all()
                or k[0, 0] <= 0.0
                or k[1, 1] <= 0.0
                or p[0, 0] <= 0.0
                or p[1, 1] <= 0.0
                or width <= 0
                or height <= 0
                or not frame_id
            ):
                raise ValueError("invalid or uncalibrated depth CameraInfo")
            if info.binning_x not in (0, 1) or info.binning_y not in (0, 1):
                raise ValueError("binned depth stream unsupported")
            if any((info.roi.x_offset, info.roi.y_offset, info.roi.width, info.roi.height)):
                raise ValueError("ROI-cropped depth stream unsupported")
            key = (width, height, frame_id, float(p[0, 0]), float(p[1, 1]), float(p[0, 2]), float(p[1, 2]))
        except (ValueError, TypeError, AttributeError) as exc:
            self.camera_key = None
            self.map_x = None
            self.map_y = None
            self.camera_error = str(exc)
            raise ValueError(self.camera_error) from exc

        if key == self.camera_key:
            return False

        u, v = np.meshgrid(
            np.arange(TARGET_WIDTH, dtype=np.float64),
            np.arange(TARGET_HEIGHT, dtype=np.float64),
        )
        # IsaacLab pinhole camera pattern samples pixel centers at (u + 0.5, v + 0.5).
        self.map_x = np.ascontiguousarray(
            (u + 0.5 - TARGET_K[0, 2]) / TARGET_K[0, 0] * key[3] + key[5],
            dtype=np.float32,
        )
        self.map_y = np.ascontiguousarray(
            (v + 0.5 - TARGET_K[1, 2]) / TARGET_K[1, 1] * key[4] + key[6],
            dtype=np.float32,
        )
        self.camera_key = key
        self.camera_error = ""
        self.map_builds += 1
        return True

    def prepare(self, image: np.ndarray, encoding: str, frame_id: str | None = None) -> tuple[np.ndarray, float]:
        """Return (flat_168_depth_m, valid_fraction)."""
        if self.camera_key is None or self.map_x is None or self.map_y is None:
            raise ValueError(self.camera_error)
        width, height, camera_frame = self.camera_key[:3]
        if image.shape != (height, width):
            raise ValueError(f"depth shape {image.shape} != expected ({height}, {width})")
        if frame_id is not None and frame_id != camera_frame:
            raise ValueError(f"depth frame_id '{frame_id}' != CameraInfo '{camera_frame}'")

        depth_m = depth_image_to_meters(image, encoding)
        valid_raw = np.isfinite(depth_m) & (depth_m > 0.0)
        depth_clean = np.where(valid_raw, depth_m, 0.0).astype(np.float32)

        remapped = cv2.remap(
            depth_clean,
            self.map_x,
            self.map_y,
            interpolation=cv2.INTER_NEAREST,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=0.0,
        )
        valid_out = np.isfinite(remapped) & (remapped >= self.min_depth) & (remapped <= self.max_depth)
        valid_fraction = float(np.mean(valid_out))
        # Matches optical_depth_image: missing/out-of-range pixels become max_depth (6.0 m).
        filled = np.where(valid_out, remapped, self.max_depth)
        filled = np.clip(filled, self.min_depth, self.max_depth).astype(np.float32)
        return np.ascontiguousarray(filled.reshape(-1)), valid_fraction
