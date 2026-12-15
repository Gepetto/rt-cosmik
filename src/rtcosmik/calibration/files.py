"""Writing a calibration in the layout :mod:`rtcosmik.camera.cam_utils` reads."""
import os
import shutil

import cv2 as cv
import numpy as np
import yaml

# The layout's paths are the reader's, so that writing and reading never disagree.
from rtcosmik.camera.cam_utils import (
    camera_bus_info, camera_manifest_path, intrinsics_path, load_camera_manifest, stereo_pose_path,
    world_pose_path)


def _write_opencv(path, values):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    storage = cv.FileStorage(path, cv.FILE_STORAGE_WRITE)
    for key, value in values.items():
        storage.write(key, value)
    storage.release()
    return path


def save_intrinsics(mtx, dist, reproj, camera_id, root):
    """Write one camera's matrix, distortion and reprojection error (px)."""
    return _write_opencv(intrinsics_path(root, camera_id),
                         {"K": mtx, "D": dist, "reproj": reproj})


def save_stereo_pose(mtx1, dist1, mtx2, dist2, R, T, rmse, cam_a, cam_b, root):
    """Write a stereo pair as ``cv2.stereoCalibrate`` gives it: ``p_b = R @ p_a + T``."""
    return _write_opencv(stereo_pose_path(root, cam_a, cam_b),
                         {"K1": mtx1, "D1": dist1, "K2": mtx2, "D2": dist2,
                          "R": R, "T": T, "rmse": rmse})


def remove_stereo_poses(root, camera_ids):
    """Remove the stereo pairs between two of ``camera_ids``, in either direction,
    before a new chain of them is written: an old pair left beside it would be read
    as well, and could place a camera where it was then."""
    for cam_a in camera_ids:
        for cam_b in camera_ids:
            path = stereo_pose_path(root, cam_a, cam_b)
            if cam_a != cam_b and os.path.isfile(path):
                os.remove(path)


#: The keys :func:`save_world_pose` writes, and nothing else.
_WORLD_POSE_KEYS = {"frame_from", "frame_to", "rotation_matrix", "translation_vector"}


def foreign_world_poses(root, camera_ids):
    """The cameras of ``camera_ids`` whose world pose this toolbox did not write: a
    folder holding anything but the file :func:`save_world_pose` writes, or that
    file with more in it, as a dataset's fits against motion capture
    (``soder.txt``, ``calib_<n>/``, a ``source_file``). A new placement of the
    cameras must neither remove nor shadow them."""
    foreign = []
    for camera_id in camera_ids:
        path = world_pose_path(root, camera_id)
        folder = os.path.dirname(path)
        entries = os.listdir(folder) if os.path.isdir(folder) else []
        if not entries:
            continue
        if entries != [os.path.basename(path)]:
            foreign.append(camera_id)
            continue
        with open(path) as handle:
            data = yaml.safe_load(handle)
        pose = data.get("camera_extrinsics") if isinstance(data, dict) else None
        if not isinstance(pose, dict) or set(pose) != _WORLD_POSE_KEYS:
            foreign.append(camera_id)
    return foreign


def foreign_world_poses_message(root, foreign, outcome):
    """How a calibration script that would write into ``root`` stops first, when
    :func:`foreign_world_poses` names the cameras ``foreign``: ``outcome`` says
    what writing there would do; the script says next what to copy where."""
    return (f"this toolbox did not write the world poses of "
            f"{', '.join(f'camera_{c}' for c in foreign)} in {root}, such as a dataset's fits "
            f"against motion capture: {outcome}. Calibrate in a folder of your own")


def _refuse_foreign(root, camera_ids):
    foreign = foreign_world_poses(root, camera_ids)
    if foreign:
        folders = [f"camera_{c} ({os.path.dirname(world_pose_path(root, c))})" for c in foreign]
        raise FileExistsError(f"this toolbox did not write the world pose of {', '.join(folders)}; "
                              "it is left as it is: calibrate in a folder of your own")


def save_relative_poses(poses, intrinsics, camera_ids, root):
    """Write cameras placed relative to the first as the chain of stereo pairs.

    ``poses[i]`` is ``(R, T)`` with ``p_i = R @ p_first + T``; ``intrinsics[i]`` is
    ``(K, D)``. The pairs between these cameras written before are removed
    (:func:`remove_stereo_poses`), and so are the world poses of all but the
    first: they would be read instead of the pairs.

    Raises:
        FileExistsError: this toolbox did not write the world pose of one of the
            others (:func:`foreign_world_poses`); nothing is written.
    """
    _refuse_foreign(root, camera_ids[1:])
    remove_stereo_poses(root, camera_ids)
    for a in range(len(camera_ids) - 1):
        (R_a, T_a), (R_b, T_b) = poses[a], poses[a + 1]
        R = R_b @ R_a.T
        T = np.asarray(T_b, float).reshape(3) - R @ np.asarray(T_a, float).reshape(3)
        save_stereo_pose(*intrinsics[a], *intrinsics[a + 1], R, T, float("nan"),
                         camera_ids[a], camera_ids[a + 1], root)
    for camera_id in camera_ids[1:]:
        shutil.rmtree(os.path.dirname(world_pose_path(root, camera_id)), ignore_errors=True)


def save_world_pose(world_R_cam, world_T_cam, camera_id, root):
    """Write a camera's pose in the world: ``p_world = R @ p_cam + T``, not inverted here.

    Raises:
        FileExistsError: this toolbox did not write the camera's world pose
            (:func:`foreign_world_poses`), which the new one would replace or
            shadow; nothing is written.
    """
    _refuse_foreign(root, [camera_id])
    R = np.asarray(world_R_cam, dtype=float).reshape(3, 3)
    T = np.asarray(world_T_cam, dtype=float).reshape(3)
    path = world_pose_path(root, camera_id)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    data = {"camera_extrinsics": {
        "frame_from": f"camera_{camera_id}",
        "frame_to": "world",
        "rotation_matrix": [[float(v) for v in row] for row in R],
        "translation_vector": [float(v) for v in T],
    }}
    with open(path, "w") as handle:
        yaml.safe_dump(data, handle, default_flow_style=False, sort_keys=False)
    return path


def _read_text(path):
    if not os.path.isfile(path):
        return None
    with open(path) as handle:
        return handle.read().strip()


def camera_hardware_info(index):
    """What can be read about the device behind a v4l2 index; unknown fields are left out."""
    sysfs = f"/sys/class/video4linux/video{index}"
    usb = os.path.realpath(os.path.join(sysfs, "device", ".."))
    info = {
        "model": _read_text(os.path.join(sysfs, "name")),
        "serial": _read_text(os.path.join(usb, "serial")),
        "product": _read_text(os.path.join(usb, "product")),
        "manufacturer": _read_text(os.path.join(usb, "manufacturer")),
    }
    vendor = _read_text(os.path.join(usb, "idVendor"))
    product = _read_text(os.path.join(usb, "idProduct"))
    if vendor and product:
        info["vendor_product"] = f"{vendor}:{product}"
    # The USB port is what tells identical cameras apart.
    info["bus_info"] = camera_bus_info(index)
    return {key: value for key, value in info.items() if value}


def save_camera_manifest(root, camera_ids, labels=None, devices=None):
    """Update ``cameras.yaml``: the hardware, and optional label, behind each camera id.

    The entries of cameras outside ``camera_ids`` are kept. A camera's hardware,
    its USB port above all, is recorded from the device it was captured from in
    this run, ``devices[camera_id]`` (a v4l2 index). A camera calibrated from
    images keeps the hardware already recorded, or gets its id and label only:
    the images say nothing of the devices attached now.

    Args:
        root: the calibration directory.
        camera_ids: the cameras of this run.
        labels: optional names, by camera id; a camera without one keeps its own.
        devices: the v4l2 index each camera was captured from, by camera id.

    Returns:
        str: the manifest's path.
    """
    labels, devices = labels or {}, devices or {}
    entries = load_camera_manifest(root) or {}
    for camera_id in camera_ids:
        old = entries.get(camera_id, {})
        hardware = (camera_hardware_info(devices[camera_id]) if camera_id in devices
                    else {key: value for key, value in old.items() if key not in ("id", "label")})
        label = labels.get(camera_id, old.get("label"))
        entries[camera_id] = {"id": int(camera_id), **({"label": label} if label else {}),
                              **hardware}
    path = camera_manifest_path(root)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as handle:
        yaml.safe_dump({"cameras": [entries[camera_id] for camera_id in sorted(entries)]}, handle,
                       default_flow_style=False, sort_keys=False)
    return path
