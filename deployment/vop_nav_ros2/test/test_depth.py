"""Unit tests for VOP-Nav V2 CameraInfo-based 12x14 depth preprocessing."""

from types import SimpleNamespace
import numpy as np
import pytest

from vop_nav_ros2.depth import RANGE_MAX_M, RANGE_MIN_M, VopDepthPreprocessor


def make_d435i_camera_info():
    return SimpleNamespace(
        header=SimpleNamespace(frame_id="camera_depth_optical_frame"),
        width=848,
        height=480,
        binning_x=0,
        binning_y=0,
        roi=SimpleNamespace(x_offset=0, y_offset=0, width=0, height=0),
        k=[428.88, 0.0, 429.46, 0.0, 428.88, 240.48, 0.0, 0.0, 1.0],
        p=[428.88, 0.0, 429.46, 0.0, 0.0, 428.88, 240.48, 0.0, 0.0, 0.0, 1.0, 0.0],
    )


def test_depth_remap_16uc1_shape_and_values():
    proc = VopDepthPreprocessor()
    assert proc.update_camera_info(make_d435i_camera_info()) is True
    assert proc.update_camera_info(make_d435i_camera_info()) is False
    assert proc.map_builds == 1

    # 2.5 m uniform depth in mm (uint16)
    img = np.full((480, 848), 2500, dtype=np.uint16)
    flat, valid_frac = proc.prepare(img, "16UC1", "camera_depth_optical_frame")
    assert flat.shape == (168,)
    assert flat.dtype == np.float32
    assert valid_frac == pytest.approx(1.0)
    assert np.allclose(flat, 2.5, atol=1e-4)


def test_depth_invalid_zeros_fill_max_range():
    proc = VopDepthPreprocessor()
    proc.update_camera_info(make_d435i_camera_info())
    img = np.zeros((480, 848), dtype=np.uint16)
    flat, valid_frac = proc.prepare(img, "16UC1", "camera_depth_optical_frame")
    assert valid_frac == 0.0
    assert np.allclose(flat, RANGE_MAX_M)


def test_depth_rejects_mismatched_frame_or_shape():
    proc = VopDepthPreprocessor()
    proc.update_camera_info(make_d435i_camera_info())
    img = np.full((480, 848), 1000, dtype=np.uint16)
    with pytest.raises(ValueError, match="frame_id"):
        proc.prepare(img, "16UC1", "wrong_frame")
    with pytest.raises(ValueError, match="shape"):
        proc.prepare(np.zeros((100, 100), dtype=np.uint16), "16UC1", "camera_depth_optical_frame")
