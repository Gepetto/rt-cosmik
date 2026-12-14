"""What a run records about itself: ``run_info.json``, without host names or paths."""
import json
import subprocess
from importlib import metadata

from rtcosmik_paper import REPO

#: The settings that decide a run's numbers, recorded with it.
RECORDED_SETTINGS = ("keys_to_track_list", "locked_joints", "fusion", "filter_type",
                     "one_euro_min_cutoff", "one_euro_beta", "ik_type", "mhe_backend",
                     "mhe_profile", "N", "cost_weights", "shoulder_reseed", "restart_residual", "fs")
#: Packages whose version can move the numbers: the human model comes from example-robot-data.
RECORDED_PACKAGES = ("example-robot-data", "pinocchio", "casadi", "numpy")


def code_version():
    """``{"commit": ..., "uncommitted": bool}`` of this repository."""
    git = lambda *args: subprocess.run(["git", "-C", str(REPO), *args], capture_output=True,
                                       text=True).stdout.strip()
    return {"commit": git("rev-parse", "--short", "HEAD") or None,
            "uncommitted": bool(git("status", "--porcelain", "--untracked-files=no"))}


def package_versions():
    versions = {}
    for name in RECORDED_PACKAGES:
        try:
            versions[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            versions[name] = None
    return versions


def write_run_info(out_dir, settings, thorax, trial, **extra):
    """Write ``out_dir/run_info.json``: code, thorax formula, trial, settings, versions, ``extra``."""
    info = {"code": code_version(), "thorax": thorax, "trial": trial,
            "settings": {key: getattr(settings, key) for key in RECORDED_SETTINGS},
            "versions": package_versions(), **extra}
    (out_dir / "run_info.json").write_text(json.dumps(info, indent=1, default=str) + "\n")
    return info
