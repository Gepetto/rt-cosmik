"""What a distribution built from the checkout ships and declares.

RT-COSMIK runs from its checkout: settings.py, weights/, config/ and output/ are
read beside it, never from an installed copy. A distribution built from a
checkout carries the package alone, with the licences of its vendored code,
whatever downloaded weights, GPU engines, calibrations or results the checkout
holds; and it declares the packages the toolbox imports that pip can install.
"""
import ast
import re
import shutil
import subprocess
import sys
import tarfile
import zipfile
from email.parser import Parser
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]

#: Imported under another name than the distribution's.
DISTRIBUTIONS = {"cv2": "opencv-python", "yaml": "PyYAML", "onnxruntime": "onnxruntime-gpu",
                 "rerun": "rerun-sdk", "rerun_cli": "rerun-sdk"}
#: Imported but left to docs/installation.md: built from source (a CasADi wheel
#: would replace the one Pinocchio was built with), or tied to the CUDA version.
NOT_DECLARED = {"pinocchio", "casadi", "example_robot_data", "acados_template", "tensorrt",
                "tensorrt_libs"}
#: Imported only by the vendored NLF backbone, and shimmed by rtcosmik.front_end.nlf.crop_network.
SHIMMED = {"florch", "simplepyutils"}
#: What a checkout holds besides the sources once it has been used.
LOCAL_FILES = ("weights/nlf/model.torchscript", "weights/yolo/detector.engine",
               "config/cam_params/cameras.yaml", "output/run/joint_angles.csv")
LICENCES = tuple(f"rtcosmik/front_end/third_party/LICENSE.{name}"
                 for name in ("nlf", "torchvision", "instanthmr"))


@pytest.fixture(scope="module")
def built(tmp_path_factory):
    """``(sdist names, wheel names, wheel metadata)`` built from a used checkout's copy."""
    pytest.importorskip("wheel")
    checkout = tmp_path_factory.mktemp("checkout")
    for name in ("setup.py", "README.md", "LICENSE", "settings.py"):
        shutil.copy(REPO_ROOT / name, checkout / name)
    for name in ("src", "scripts"):
        shutil.copytree(REPO_ROOT / name, checkout / name,
                        ignore=shutil.ignore_patterns("__pycache__", "*.egg-info"))
    for name in LOCAL_FILES:
        (checkout / name).parent.mkdir(parents=True, exist_ok=True)
        (checkout / name).write_text("local\n")
    dist = checkout / "dist"
    subprocess.run([sys.executable, "setup.py", "-q", "sdist", "-d", str(dist), "bdist_wheel", "-d", str(dist)],
                   cwd=checkout, check=True, capture_output=True)
    with tarfile.open(next(dist.glob("*.tar.gz"))) as sdist:
        sdist_names = sdist.getnames()
    with zipfile.ZipFile(next(dist.glob("*.whl"))) as wheel:
        wheel_names = wheel.namelist()
        metadata = wheel.read(next(n for n in wheel_names if n.endswith(".dist-info/METADATA")))
    return sdist_names, wheel_names, Parser().parsestr(metadata.decode())


def imported_packages(*roots):
    """Top-level names of the third-party modules imported under ``roots``."""
    names = set()
    for root in roots:
        for path in Path(root).rglob("*.py"):
            for node in ast.walk(ast.parse(path.read_text(), filename=str(path))):
                if isinstance(node, ast.Import):
                    names.update(alias.name.split(".")[0] for alias in node.names)
                elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
                    names.add(node.module.split(".")[0])
    return names - set(sys.stdlib_module_names) - {"rtcosmik"}


def distribution(requirement):
    """The normalized distribution name of a requirement such as ``numpy<2``."""
    return re.split(r"[\s;<>=!~\[]", requirement, maxsplit=1)[0].lower().replace("_", "-")


def test_a_built_distribution_ships_the_package_alone(built):
    sdist, wheel, _ = built
    for kind, names in (("sdist", sdist), ("wheel", wheel)):
        assert [n for n in names if n.endswith(LOCAL_FILES)] == [], kind
        assert [l for l in LICENCES if not any(n.endswith(l) for n in names)] == [], kind
    # No scripts or data files installed outside the package.
    assert [n for n in wheel if ".data/" in n] == []


def test_the_declared_dependencies_are_the_pip_packages_the_toolbox_imports(built):
    *_, metadata = built
    imported = imported_packages(REPO_ROOT / "src" / "rtcosmik", REPO_ROOT / "scripts" / "python")
    expected = {distribution(DISTRIBUTIONS.get(name, name)) for name in imported - NOT_DECLARED - SHIMMED}
    # Older wheel versions write "numpy (<2)".
    requires = [re.sub(r"[\s()]", "", r) for r in metadata.get_all("Requires-Dist", [])]
    assert sorted({distribution(r) for r in requires}) == sorted(expected)
    assert "numpy<2" in requires
    assert metadata["Requires-Python"] == ">=3.10"
