"""The cameras themselves: the attached devices, which one is which camera of a
calibration (``cameras.yaml``, by USB port), and their recordings.

The calibration's own files are :mod:`rtcosmik.calibration.files`'s.
"""
import glob
import logging
import os
import subprocess

import cv2 as cv
import yaml

LOGGER = logging.getLogger(__name__)


def _video_nodes(listing):
    """``[(device name, [its /dev/video numbers])]`` from ``v4l2-ctl --list-devices``."""
    devices = []
    for device in listing.split("\n\n"):
        lines = [line.strip() for line in device.splitlines() if line.strip()]
        numbers = [line[len("/dev/video"):] for line in lines[1:] if line.startswith("/dev/video")]
        if numbers:
            devices.append((lines[0], [int(number) for number in numbers if number.isdigit()]))
    return devices


def _unopened_cameras(opened):
    """``{index: name}`` of the devices v4l2 lists of which no node is in
    ``opened``: another program is using them."""
    try:
        listing = subprocess.run(["v4l2-ctl", "--list-devices"], stdout=subprocess.PIPE,
                                 stderr=subprocess.PIPE, text=True, check=False).stdout
    except OSError:         # no v4l2-ctl
        return {}
    return {nodes[0]: name for name, nodes in _video_nodes(listing)
            if nodes and not set(nodes) & set(opened)}


def list_cameras():
    """
    Use v4l2-ctl to list all connected cameras and their device paths.
    Returns a dictionary of camera indices and associated device names.
    """
    cameras = {}

    try:
        result = subprocess.run(
            ["v4l2-ctl", "--list-devices"],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            check=False,
        )

        output = result.stdout

        if not output.strip():
            LOGGER.warning(
                "v4l2-ctl returned no camera information. stderr: %s",
                result.stderr.strip(),
            )
            return cameras

        for device_name, nodes in _video_nodes(output):
            # A physical camera can expose several /dev/video* nodes.
            # Test each one and keep the first node that OpenCV can actually open.
            for index in nodes:
                cap = cv.VideoCapture(index, cv.CAP_V4L2)

                if cap.isOpened():
                    cameras[index] = device_name
                    cap.release()
                    break

                cap.release()

        if result.returncode != 0:
            LOGGER.warning(
                "v4l2-ctl exited with code %d, but usable cameras were still found. "
                "stderr: %s",
                result.returncode,
                result.stderr.strip(),
            )

    except Exception as e:
        LOGGER.exception("Error while discovering V4L2 cameras: %s", e)

    return cameras


# ---------------------------------------------------------------------------
# Which physical camera is which
# ---------------------------------------------------------------------------
#
# The ids in the layout are v4l2 indices, which record the order the kernel
# happened to enumerate devices in. They are not identity: replugging a camera,
# or simply rebooting, can hand index 0 to a different camera. Nothing in the
# calibration would notice, so one camera's intrinsics and pose would be applied
# to another, producing a plausible-looking but wrong reconstruction.
#
# A calibration may therefore carry a ``cameras.yaml`` recording the hardware
# behind each id when it was calibrated. When present it is used to map the
# indices seen now onto the ids they were calibrated as.


def camera_manifest_path(config_path):
    """Path to the record of which physical camera each id refers to."""
    return os.path.join(config_path, "cameras.yaml")


def load_camera_manifest(config_path):
    """Read a calibration's camera manifest, or None when it has none."""
    path = camera_manifest_path(config_path)
    if not os.path.isfile(path):
        return None
    with open(path) as handle:
        data = yaml.safe_load(handle) or {}
    entries = data.get("cameras", [])
    return {int(entry["id"]): entry for entry in entries if "id" in entry}


def camera_bus_info(index):
    """The USB port path behind a v4l2 index, or None.

    The port path is what distinguishes otherwise identical cameras: units of
    the same model commonly share a placeholder serial number, so a serial
    cannot tell two of them apart.
    """
    try:
        output = subprocess.check_output(
            ["v4l2-ctl", "-d", f"/dev/video{index}", "--info"],
            stderr=subprocess.DEVNULL).decode()
    except Exception:
        return None
    for line in output.splitlines():
        if "Bus info" in line:
            return line.split(":", 1)[1].strip()
    return None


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


def select_live_cameras(config_path, camera_ids):
    """Find the attached device behind each requested camera.

    ``camera_ids`` are calibration ids -- the ``camera_<i>`` of the calibration
    files, as in ``settings.cameras`` or ``--cameras`` -- not device numbers.
    Every attached device is matched to the id it was calibrated as: by its USB
    port when the calibration has a ``cameras.yaml``, by its v4l2 index
    otherwise. Only the requested cameras are kept. Anything else plugged in,
    such as a laptop's built-in webcam, stays closed instead of being opened
    and paired with another camera's calibration.

    Args:
        config_path (str): calibration root, possibly holding ``cameras.yaml``.
        camera_ids (Sequence[int]): calibration ids to open, in order.

    Returns:
        list[int]: the v4l2 index of each requested camera, in ``camera_ids``
        order.

    Raises:
        RuntimeError: when a requested camera is not attached, or another
            program is using it. The message lists
            what is attached and which camera each device was recognised as.
    """
    attached = list_cameras()
    manifest = load_camera_manifest(config_path) or {}
    by_bus = {entry["bus_info"]: camera_id
              for camera_id, entry in manifest.items() if entry.get("bus_info")}

    recognised = {}  # v4l2 index -> calibration id, None for a device that is none
    for index in sorted(attached):
        bus = camera_bus_info(index) if by_bus else None
        camera_id = by_bus.get(bus) if bus else None
        if camera_id is None and index not in by_bus.values():
            # Not known by its port, so its index stands in for its id, as in a
            # calibration without a manifest. Not when the manifest puts that id
            # on another port, though: this device merely got the number, as a
            # built-in webcam gets /dev/video0.
            camera_id = index
        recognised[index] = camera_id

    devices = {}
    for index, camera_id in recognised.items():
        if camera_id in camera_ids and camera_id not in devices:
            devices[camera_id] = index

    missing = [c for c in camera_ids if c not in devices]
    if missing:
        found = "; ".join(
            f"/dev/video{index} ({attached[index]}) is "
            + (f"camera_{camera_id}" if camera_id is not None else "not a calibrated camera")
            for index, camera_id in recognised.items())
        unopened = _unopened_cameras(attached)
        if unopened:
            names = ", ".join(f"/dev/video{index} ({name})" for index, name in unopened.items())
            raise RuntimeError(
                f"Camera(s) {missing} requested but not available. Attached but could not be "
                f"opened, probably because another program is using it: {names}. Close that "
                f"program (`fuser -v {' '.join(f'/dev/video{index}' for index in unopened)}` "
                f"on this computer finds it). Opened: {found or 'nothing'}.")
        raise RuntimeError(
            f"Camera(s) {missing} requested but not attached. "
            f"Attached: {found or 'nothing (is v4l2-ctl installed?)'}. "
            "Plug them in, or request the cameras you have with --cameras or "
            "settings.cameras.")

    for camera_id in camera_ids:
        index = devices[camera_id]
        LOGGER.info("camera_%d is /dev/video%d (%s)", camera_id, index, attached[index])
    for index in recognised:
        if index not in devices.values():
            LOGGER.info("Leaving /dev/video%d (%s) closed: not a requested camera.",
                        index, attached[index])
    return [devices[c] for c in camera_ids]


def recorded_videos(folder, camera_ids):
    """Each camera's recording in ``folder``: ``camera_<id>.mp4``, as datasets
    have them, or else ``camera_<id>.mkv``, as a live session records them. What a camera
    recorded after it was unplugged and plugged back (``camera_<id>.2.mkv``, ...) is not
    read, and the log says so.

    Raises:
        FileNotFoundError: a camera has neither; they are all listed.
    """
    found = [next((path for path in (os.path.join(str(folder), f"camera_{camera}{suffix}")
                                     for suffix in (".mp4", ".mkv")) if os.path.isfile(path)), None)
             for camera in camera_ids]
    missing = [camera for camera, path in zip(camera_ids, found) if path is None]
    if missing:
        raise FileNotFoundError(f"missing recordings in {folder}: " + ", ".join(
            f"camera_{camera}.mp4 (or .mkv)" for camera in missing))
    for camera, path in zip(camera_ids, found):
        later = sorted(glob.glob(os.path.join(glob.escape(str(folder)), f"camera_{camera}.[0-9]*.mkv")))
        if later and path.endswith(".mkv"):
            LOGGER.warning("[CAP] camera %s was unplugged during this recording: what it recorded "
                           "afterwards (%s) is not read, and all cameras stop where its first part "
                           "ends", camera, ", ".join(map(os.path.basename, later)))
    return found
