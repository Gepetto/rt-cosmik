"""NLF's perspective crop, restated for the TensorRT backend (rtcosmik.front_end.nlf.crops).

Each box is seen by a virtual camera turned towards its centre, whose image the
crop is; landmarks found in the crop go back to the view's camera frame.
"""
import numpy as np
import pytest
import torch

from rtcosmik.front_end.nlf import crops

K = np.array([[[1000.0, 0.0, 640.0], [0.0, 1000.0, 360.0], [0.0, 0.0, 1.0]]])
CENTRED = [[540.0, 160.0, 200.0, 400.0]]     # x, y, width, height: centred on (640, 360)
ASIDE = [[900.0, 100.0, 150.0, 300.0]]       # centred on (975, 250)


def test_the_crop_of_a_centred_box_zooms_its_longest_side_to_the_crop():
    geometry = crops.crop_geometry(K, CENTRED, (720, 1280))

    assert np.allclose(geometry.R[0], np.eye(3), atol=1e-12)
    assert geometry.zoom[0] == pytest.approx(256 / 400)
    assert geometry.K_crop[0, 0, 0] == pytest.approx(640.0)
    assert geometry.K_crop[0, :2, 2].tolist() == [128.0, 128.0]


def test_the_crop_camera_looks_at_the_box_centre():
    geometry = crops.crop_geometry(K, ASIDE, (720, 1280))
    R = geometry.R[0]

    assert np.allclose(R @ R.T, np.eye(3), atol=1e-12)
    assert np.linalg.det(R) == pytest.approx(1.0)
    seen = geometry.K_crop[0] @ R @ np.linalg.inv(K[0]) @ np.array([975.0, 250.0, 1.0])
    assert np.allclose(seen[:2] / seen[2], [128.0, 128.0], atol=1e-9)


def test_a_landmark_on_the_crop_axis_returns_to_the_box_centre():
    geometry = crops.crop_geometry(K, ASIDE, (720, 1280))
    R = torch.from_numpy(geometry.R).float()

    poses3d, poses2d = crops.to_camera_frame(torch.tensor([[[0.0, 0.0, 3000.0]]]), R,
                                             torch.from_numpy(K).float())

    assert torch.linalg.norm(poses3d).item() == pytest.approx(3000.0, rel=1e-6)
    assert torch.allclose(poses2d[0, 0], torch.tensor([975.0, 250.0]), atol=1e-2)


def test_the_crop_shows_the_image_region_of_its_box():
    image = torch.zeros(1, 3, 720, 1280)
    image[:, 0, :, 640:] = 1.0                            # red right of the principal point

    crop, K_crop, R = crops.crop_views(image, K, np.array(CENTRED), [0])

    assert crop.shape == (1, 3, 256, 256) and K_crop.shape == R.shape == (1, 3, 3)
    assert crop[0, 0, :, :120].max() < 0.01 and crop[0, 0, :, 136:].min() > 0.99
    assert crop[0, 1].max() < 0.01


def test_outside_the_image_the_crop_is_white():
    image = torch.zeros(1, 3, 720, 1280)
    beyond = [[1200.0, 300.0, 200.0, 200.0]]              # half of it past the right edge

    crop, _, _ = crops.crop_views(image, K, np.array(beyond), [0])

    assert crop[0, :, :, 250:].min() > 0.99 and crop[0, :, :, :100].max() < 0.01
