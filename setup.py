from pathlib import Path

from setuptools import find_packages, setup

# RT-COSMIK runs from its checkout: settings.py, weights/, config/ and output/
# are read beside it (docs/installation.md). A distribution carries the package
# alone, so that no downloaded weights, GPU engines, calibrations or results of
# the checkout it is built from are ever shipped.
ROOT = Path(__file__).parent.resolve()

readme_path = ROOT / "README.md"
long_description = readme_path.read_text(encoding="utf-8") if readme_path.exists() else ""

setup(
    name="RT-COSMIK",
    version="0.1.0",
    description="Real-time low-cost and open-source toolbox for markerless inverse kinematics",
    long_description=long_description,
    long_description_content_type="text/markdown",
    url="https://github.com/Gepetto/rt-cosmik",
    maintainer="Maxime Sabbah",
    maintainer_email="msabbah@laas.fr",
    license="BSD-2-Clause",
    packages=find_packages(where="src"),
    package_dir={"": "src"},
    # The licences of the vendored NLF backbone and InstantHMR inference.
    package_data={"rtcosmik.front_end.third_party": ["LICENSE.*"]},
    # What pip can install safely. Pinocchio with CasADi support,
    # example-robot-data and acados are built from source, and a CasADi wheel
    # would replace the one Pinocchio was built with; TensorRT's wheel follows
    # the CUDA version. docs/installation.md installs them.
    install_requires=[
        "numpy<2",  # the compiled dependencies are built against numpy 1
        "scipy",
        "PyYAML",
        "opencv-python",
        "pandas",
        "matplotlib",
        # The viewer's server is this package's own program: the SDK and the
        # viewer always match. Pinned exactly: Rerun's API changes between
        # releases.
        "rerun-sdk==0.46.1",
        "viser==1.1.1",  # the live viewer
        "quadprog",
        "pynput",
        "torch",
        "torchvision",
        "ultralytics",
    ],
    # settings.pose_estimator = "instanthmr" (docs/installation.md).
    extras_require={"instanthmr": ["onnxruntime-gpu>=1.23"]},
    python_requires=">=3.10",
)
