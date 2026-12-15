"""NLF's perspective crop: each detected person seen by a virtual camera turned towards them.

What the released NLF model does around its crop network for one pass (no
test-time augmentation, no lens distortion), restated so that the crops can go
through the TensorRT engine (:mod:`rtcosmik.front_end.nlf.crop_network`): the crop camera of
each box, the crop sampled from the image, and the landmarks back in the view's
camera frame.

The geometry of the crop cameras (a few 3x3 matrices per box) is computed on the
CPU in float64 and sent to the GPU in one copy; only the per-pixel work, the
sampling grids, the linear-light pyramid and the sampling itself, runs on the GPU.
"""
from collections import namedtuple

import numpy as np
import torch
import torch.nn.functional as F

SIDE = 256
GAMMA = 0.8          # the release's gamma for a single pass
PYRAMID_LEVELS = 3

Geometry = namedtuple("Geometry", "K_crop R zoom level back sample")
"""float64 arrays per box: ``K_crop``, ``R``, ``back`` = inv(K_crop R) (B, 3, 3), ``zoom`` (B,),
``level`` (B,) pyramid level, ``sample`` (B, 2, 3) taking a crop ray to the normalised
coordinates of ``grid_sample`` in the image of that level."""


def _crop_geometry64(K, boxes, side):
    """(B, 3, 3) K_crop, R and (B,) zoom in float64, from (B, 3, 3) K and (B, 4) xywh boxes."""
    x, y, w, h = boxes.T
    cx, cy = x + w / 2, y + h / 2
    points = np.stack((np.stack((cx, cy), 1), np.stack((cx, y), 1), np.stack((x + w, cy), 1),
                       np.stack((cx, y + h), 1), np.stack((x, cy), 1)), 1)
    rays = np.concatenate((points, np.ones_like(points[..., :1])), -1) @ np.linalg.inv(K).transpose(0, 2, 1)
    rays = np.concatenate((rays[..., :2] / rays[..., 2:], np.ones_like(rays[..., :1])), -1)

    new_z = rays[:, 0] / np.linalg.norm(rays[:, 0], axis=-1, keepdims=True)
    new_x = np.cross(new_z, np.array([0.0, -1.0, 0.0]))
    sideways = np.stack((new_z[:, 2], np.zeros_like(new_z[:, 2]), -new_z[:, 0]), 1)
    new_x = np.where(np.linalg.norm(new_x, axis=-1, keepdims=True) == 0, sideways, new_x)
    new_x = new_x / np.linalg.norm(new_x, axis=-1, keepdims=True)
    R = np.stack((new_x, np.cross(new_z, new_x), new_z), 1)

    sides = rays[:, 1:] @ (K @ R).transpose(0, 2, 1)
    sides = sides[..., :2] / sides[..., 2:]
    size = np.maximum(np.linalg.norm(sides[:, 0] - sides[:, 2], axis=-1),
                      np.linalg.norm(sides[:, 1] - sides[:, 3], axis=-1))
    zoom = side / size
    K_crop = np.zeros_like(K)
    K_crop[:, :2, :2] = K[:, :2, :2] * zoom[:, None, None]
    K_crop[:, :2, 2] = side / 2
    K_crop[:, 2, 2] = 1.0
    return K_crop, R, zoom


def crop_geometry(K, boxes, image_hw, side=SIDE):
    """The crop cameras of ``boxes`` and how to sample them from (H, W) images; float64 arrays.

    Args:
        K: (B, 3, 3) intrinsics of the view each box is in.
        boxes: (B, 4) boxes as x, y, width, height, in pixels.
        image_hw: (height, width) of the images.

    Returns:
        Geometry: ``K_crop`` and ``R`` are the crop camera: its intrinsics, and
        the rotation taking camera-frame points to it; ``zoom`` its pixel zoom.
    """
    K, boxes = np.asarray(K, np.float64), np.asarray(boxes, np.float64)
    K_crop, R, zoom = _crop_geometry64(K, boxes, side)
    with np.errstate(divide="ignore"):
        level = np.clip(np.floor(-np.log2(zoom)), 0, PYRAMID_LEVELS - 1).astype(int)
    back = np.linalg.inv(K_crop @ R)
    # Image pixel of a crop ray at the box's level, then to grid_sample's [-1, 1]
    # (align_corners): x' = x * 2 / (size - 1) - 1, with the level's half-pixel shift.
    factor = 0.5 ** level
    shift = (factor - 1.0) / 2.0
    half = np.zeros((len(level), 3, 3))
    half[:, 0, 0] = half[:, 1, 1] = factor
    half[:, :2, 2] = shift[:, None]
    half[:, 2, 2] = 1.0
    pixel = half @ K                                                   # (B, 3, 3)
    H, W = image_hw
    size = np.stack((W // 2 ** level, H // 2 ** level), 1).astype(np.float64)   # (B, 2) x, y
    sample = pixel[:, :2] * (2.0 / (size - 1))[..., None]
    sample[:, :, 2] -= 1.0
    return Geometry(K_crop, R, zoom, level, back, sample)


_GRIDS = {}


def _pixel_grid(side, device):
    """Crop pixel coordinates x and y, each (side * side,) float32 in row-major order, cached."""
    key = (side, str(device))
    if key not in _GRIDS:
        y, x = torch.meshgrid(torch.arange(side, device=device, dtype=torch.float32),
                              torch.arange(side, device=device, dtype=torch.float32), indexing="ij")
        _GRIDS[key] = (x.reshape(-1), y.reshape(-1))
    return _GRIDS[key]


def sample_crops(images, geometry, image_ids, side=SIDE):
    """Warp (C, 3, H, W) RGB images in [0, 1] into one (B, 3, side, side) crop per box.

    Sampled in linear light from a box-filtered pyramid, outside pixels white.
    Only the images and pyramid levels some box uses are computed.
    """
    device, B = images.device, len(image_ids)
    # Elementwise float32 multiply-adds, not matrix products: with TF32 on (see
    # nlf.set_inference_precision) a batched float32 product runs in TF32, about
    # 1e-4 off, which moves many fp16 sampling coordinates.
    matrices = np.concatenate((geometry.back.reshape(B, 9), geometry.sample.reshape(B, 6)), 1)
    matrices = torch.from_numpy(matrices.astype(np.float32)).to(device)
    back, sample = matrices[:, :9].reshape(B, 3, 3), matrices[:, 9:].reshape(B, 2, 3)
    gx, gy = _pixel_grid(side, device)                                        # (S*S,) each

    rays = torch.addcmul(back[:, :, 2:], back[:, :, :1], gx)                 # (B, 3, S*S)
    rays.addcmul_(back[:, :, 1:2], gy)
    rays = rays[:, :2] / rays[:, 2:]
    coords = torch.addcmul(sample[:, :, 2:], sample[:, :, :1], rays[:, :1])  # (B, 2, S*S)
    coords.addcmul_(sample[:, :, 1:2], rays[:, 1:])
    coords = coords.transpose(1, 2).reshape(B, side, side, 2).to(images.dtype)

    used = sorted(set(image_ids))
    position = {view: k for k, view in enumerate(used)}
    source = images if used == list(range(len(images))) else images[used]
    linear = torch.rsub(torch.pow(source, 2.2), 1)
    levels = [linear]
    for _ in range(1, int(geometry.level.max()) + 1):
        levels.append(F.avg_pool2d(levels[-1], 2, 2))

    crops = None
    for level in sorted(set(geometry.level.tolist())):
        boxes = [i for i in range(B) if geometry.level[i] == level]
        views = [position[image_ids[i]] for i in boxes]
        inputs = levels[level] if views == list(range(len(levels[level]))) else levels[level][views]
        grid = coords if len(boxes) == B else coords[boxes]
        out = F.grid_sample(inputs, grid, mode="bilinear", padding_mode="zeros", align_corners=True)
        if len(boxes) == B:
            crops = out
        else:
            if crops is None:
                crops = out.new_empty((B, *out.shape[1:]))
            crops[boxes] = out
    crops = crops.neg_().add_(1).clamp_(0, 1)
    return crops.pow_(GAMMA / 2.2)


def crop_views(images, K, boxes, image_ids, side=SIDE):
    """Crops of ``boxes`` from the views ``image_ids``, with their crop cameras.

    Args:
        images: (C, 3, H, W) RGB images in [0, 1].
        K: (B, 3, 3) float64 numpy intrinsics of each box's view.
        boxes: (B, 4) float64 numpy xywh boxes.
        image_ids: the view of each box.

    Returns:
        ``(crops, K_crop, R)``: (B, 3, side, side) crops, and float32 (B, 3, 3) tensors on
        the images' device.
    """
    geometry = crop_geometry(K, boxes, images.shape[2:], side)
    crops = sample_crops(images, geometry, list(image_ids), side)
    cams = torch.from_numpy(np.stack((geometry.K_crop, geometry.R)).astype(np.float32))
    cams = cams.to(images.device)
    return crops, cams[0], cams[1]


def to_camera_frame(points, R, K):
    """Crop-frame (B, P, 3) landmarks back in each view's camera frame, with their pixels."""
    poses3d = (points.double() @ R.double()).float()
    pixels = F.pad(poses3d[..., :2] / poses3d[..., 2:], (0, 1), value=1.0)
    return poses3d, pixels @ K[:, :2, :].transpose(1, 2)
