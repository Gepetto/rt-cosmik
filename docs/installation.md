# Installation

RT-COSMIK runs on Linux with an NVIDIA GPU. The simplest way to get its full
software stack is the Docker image: one script builds it and starts it. VS Code
can open the same image as a dev container, and the image's recipe doubles as
the reference for a native install.

## Requirements

- Linux on x86-64. Ubuntu 24.04 is the tested system.
- An NVIDIA GPU, Turing (2018) or newer, and its driver, 580 or newer: the image
  uses CUDA 13.
- For Docker: [Docker Engine](https://docs.docker.com/engine/install/) and, for
  GPU runs, the [NVIDIA Container Toolkit](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/latest/install-guide.html).
- For live capture: USB webcams that stream MJPEG (see
  [Your own cameras](own-cameras.md)).

## Docker

```bash
git clone https://github.com/Gepetto/rt-cosmik.git
cd rt-cosmik
docker/run.sh
```

The first call builds the image `rt-cosmik:latest` from
[`docker/Dockerfile`](https://github.com/Gepetto/rt-cosmik/blob/main/docker/Dockerfile). It compiles CasADi, Pinocchio and
acados from source, so it can take around an hour on a workstation and needs
memory: compile jobs are capped by the RAM available, and if the build is still
killed for lack of memory, add swap.

Each call then starts a container with:

- the GPU;
- every device under `/dev`, so the cameras;
- the host network, so the viewer's URL opens in the host's browser;
- the host's display, for the OpenCV windows of camera calibration;
- your checkout mounted at `/root/workspace/rt-cosmik`.

The container is removed when you exit it. Everything worth keeping lives in
the checkout: models in `weights/`, solvers in `ocp/`, calibrations in
`config/cam_params/`, results in `output/`, the sample in `data/`. The container
runs as root, but what it writes there is handed back to you when it exits, so
you can edit or delete it without sudo.

Other uses:

```bash
docker/run.sh python3 -m pytest tests/unit   # run one command in the container
docker/run.sh --build                        # rebuild the image, e.g. after a Dockerfile change
docker/run.sh --cpu python3 -m pytest tests/unit  # without NVIDIA devices or drivers
```

The same image supports the standalone toolbox and the ROS 2 bridge, which
comes with this repository in `ros2/rtcosmik_ros` ([Publish to ROS 2](howto/ros2.md)),
including RViz, `robot_state_publisher`, TF and the required messages. In the
container, `./rtcosmik live --ros` builds and launches it. The bridge remains
optional: nothing else needs it.

### What the image contains

The pinned versions preserve the working environment used during development;
they are not minimum requirements or a claim that newer versions are
incompatible. Source versions are build arguments in `docker/Dockerfile`, and
Python package pins are in `docker/requirements.txt`. When upgrading, run
`docker/check.sh` to check imports, solver generation, the sample pipeline and
the ROS overlay. After a change of TensorRT, CasADi, fatrop or acados,
`./rtcosmik setup` builds the engines or the solvers again.

| Component | Version |
|---|---|
| Base image | `nvidia/cuda:13.2.0-cudnn-runtime-ubuntu24.04` |
| Python, numpy | 3.12, 2.5.5 |
| PyTorch | 2.15.0 (CUDA 13.2) |
| TensorRT | 10.16.1.11 |
| ONNX Runtime | 1.32.0 |
| ultralytics (person detector) | 8.4.263 |
| ROS 2 | Jazzy (ROS base, RViz and overlay build tools) |
| CasADi | 3.8.2, with fatrop and IPOPT |
| fatrop, blasfeo | 1.2.0, 0.1.4.3 |
| eigenpy, coal | 3.13.0, 3.0.3 |
| Pinocchio | 4.2.0, with CasADi and collision support |
| example-robot-data | commit `d40d936` of [its `devel` branch](https://github.com/Gepetto/example-robot-data) (provides the human model, with hands and toes) |
| acados | commit `94e3cd8` (v0.6.2-58), for CasADi 3.8.2 |
| FAH (`hand_estimator = "fah"`) | commit `4c0902a`, patched by `docker/patches/fah.patch`; its engine builder's environment `/opt/fah-build`: Python 3.12, PyTorch 2.11 (CPU), nvidia-modelopt 0.49, the image's TensorRT |

Eigenpy and coal are compiled too: ROS's packages are built for numpy 1 and
crash with numpy 2. Pinocchio is compiled against them with CasADi support,
which the standard ROS package does not provide. The custom CasADi/fatrop and
acados builds are kept for the solver backends, together with the pinned
example-robot-data human model.

Python dependencies are installed with a pinned `uv` in a virtual environment at `/usr/local`,
alongside the source-built Python bindings. It can read the system packages
needed by ROS, and a `dist-packages` alias makes its packages visible to ROS
scripts that use `/usr/bin/python3`. The mounted checkout is registered with a
`.pth` file, as are ROS's Python package directories; no shell activation or
extra `PYTHONPATH` is needed for these imports. Native
libraries are registered with `ldconfig`.

APT and Python downloads use BuildKit cache mounts. C/C++ compilation uses
`ccache` with a separate cache mount. Application requirements and `uv` are
installed after the native libraries: updating them does not rebuild CasADi or
Pinocchio. PyTorch and TensorRT also precede the application requirements, so
utility updates reuse their large layers. NumPy is installed before compilation
because its ABI matters to the bindings. The CUDA runtime base omits the CUDA
compiler, profiler and development
archives; C/C++ compilers and acados headers remain available for solver generation.
ONNX Runtime runs InstantHMR; its releases support TensorRT 10, not yet 11.
PyTorch 2.15 is the last with `torch.jit.load`, which opens NLF's and FAH's models.

Source downloads use Docker
`ADD`, with release tarballs or pinned commit archives and the required
submodules. Temporary source and build trees are removed after installation;
acados sources remain available for runtime solver generation. The final
environment and source archive checksums are recorded in `/opt/manifest`.

To override the automatic compile-job limit when building directly:

```bash
docker build --build-arg MAKE_JOBS=2 -t rt-cosmik:latest docker
```

## VS Code dev container

With the [Dev Containers](https://code.visualstudio.com/docs/devcontainers/containers)
extension, open the checkout and run **Dev Containers: Reopen in Container**. It
builds the same image and opens the checkout inside it, with the same access to
the GPU, the cameras, the network and the display
([`.devcontainer/devcontainer.json`](https://github.com/Gepetto/rt-cosmik/blob/main/.devcontainer/devcontainer.json)).
Files written from the dev container stay root's on the host
until `docker/run.sh true`, run from the host, hands them back.

## Native install

Without Docker, follow [`docker/Dockerfile`](https://github.com/Gepetto/rt-cosmik/blob/main/docker/Dockerfile) on Ubuntu
24.04: it is the tested recipe, step by step. The points that matter:

1. **numpy 2**, which the compiled dependencies are built against.
2. **PyTorch with CUDA**, then `ultralytics`, `opencv-python`,
   `viser` (the viewer), `pandas`, `quadprog`, `onnx` and `tensorrt`.
3. **Pinocchio with CasADi support** (`-DBUILD_WITH_CASADI_SUPPORT=ON`), and
   **example-robot-data**, which provides the human model.
4. **acados**, for the default solver backend. `scripts/bash/setup_env.sh --acados`,
   run as root, builds it next to the repository, at the revisions the Docker
   image builds, and exports `ACADOS_SOURCE_DIR` (from `/etc/profile.d`). Install its
   Python interface with `--no-deps`: otherwise pip installs a CasADi wheel over
   the one Pinocchio was built with, and `pinocchio.casadi` breaks.
5. **ffmpeg** and **v4l-utils** (`sudo apt install ffmpeg v4l-utils`), which open
   and list the cameras.
6. **RT-COSMIK itself**, which runs from its checkout: `settings.py`, `weights/`,
   `config/` and `output/` are read beside it, and the scripts are run from
   `scripts/python/`. `pip install -e .` from the checkout makes `rtcosmik`
   importable and installs what pip can install safely: points 1 and 2 without
   `onnx` and `tensorrt`, with `scipy`, `PyYAML` and `matplotlib`. Install
   PyTorch first, otherwise pip takes its default build. Points 3 and 4 and
   TensorRT stay manual. Or `scripts/bash/setup_env.sh`, which installs no
   package: it writes a `.pth` into the system site-packages (needs root), which
   makes `rtcosmik` importable for every interpreter, including ROS 2's, where
   the system setuptools is too old for editable installs.

## Models and solver

```bash
./rtcosmik setup
```

This prepares what `settings.py` selects: the models, InstantHMR's or FAH's
files if they are chosen, and the inverse kinematics solver. Run it again after
changing `settings.py`: what is ready is kept. It calls the scripts below, which
can also be run by themselves.

### NLF and the person detector

`scripts/bash/fetch_models.sh` downloads the NLF and YOLO weights into `weights/`: NLF's and yolov10n's
are checked against their checksums, yolo11n and yolo26n come from ultralytics.
A file already there is kept (if intact, for the checked ones), so running the
script again downloads nothing new. It then exports a TensorRT
engine of the detector chosen by `yolo_model` in `settings.py` for each camera
count from 1 to 6, at `yolo_imgsz`, and one more for tiled detection (`detection_mode`), at
`yolo_tiled_imgsz`, whatever the settings select, so either detection mode can
be chosen later without building anything. Engines are built non-dynamic, so the
batch size is fixed at export time and the pipeline picks the engine matching
the cameras in use. Build a subset with `BATCHES="2 4"`, and engines of other
detectors with `YOLO_EXPORT_MODELS="yolo11n yolo26n"`. Last, it builds the NLF
engine (below).

An engine only works on the GPU model and with the TensorRT version that built
it. After changing either, delete `weights/yolo/*.engine` and run the script
again.

### NLF engine

NLF runs as a TensorRT engine of its crop network (`nlf_backend = "tensorrt"`,
the default); `nlf_backend = "torchscript"` runs the released model instead,
without an engine. `fetch_models.sh` builds the engine last, with:

```bash
python3 scripts/python/core/export_nlf_engine.py --if-needed
```

This writes `weights/nlf/nlf_s_multi_0.2.2.engine` (`nlf_engine_path`), for the
landmarks of `nlf_indices`, and next to it a `.json` naming what it was built
from. It takes about a minute on an idle workstation GPU and needs the `onnx` package.
With `--if-needed` an engine that still matches is kept; without it, the engine
is always rebuilt.

The engine is refused at startup, naming this command, when it is missing or no
longer matches: rebuild it after changing `nlf_indices` or the NLF weights,
after upgrading TensorRT, and on another GPU model (running `fetch_models.sh`
again does it).

### InstantHMR

`pose_estimator = "instanthmr"` estimates the landmarks with
[InstantHMR](https://github.com/Naturalpad-studio/InstantHMR) instead of NLF.
`./rtcosmik setup` downloads its files when it is selected, with:

```bash
scripts/bash/fetch_instanthmr.sh     # or: scripts/bash/fetch_models.sh --instanthmr
```

This writes into `weights/instanthmr/` (`instanthmr_dir`) its two models, its
body model and MHR's SMPL-X mapping (which places RT-COSMIK's landmarks on its
mesh), from pinned revisions, each checked against its sha256. The InstantHMR
weights come under the [SAM License](https://github.com/Naturalpad-studio/InstantHMR/blob/main/LICENSE-SAM):
`instanthmr_model = "medium"` is for non-commercial use only,
`"medium-commercial"`, the default, has no such restriction. InstantHMR runs on
ONNX Runtime (`onnxruntime-gpu`, in the Docker image; natively,
`pip install -e '.[instanthmr]'`), on its TensorRT provider when TensorRT is
installed, else on CUDA, slower, as the log says. The first run builds its
TensorRT engine for the GPU, about 2.5 minutes, and keeps it in
`weights/instanthmr/trt_cache/`.

### FAH (hands)

`hand_estimator = "fah"` adds each hand's 21 joints, from
[FAH](https://github.com/noahcao/FAH). FAH is in the Docker image, patched to
run without MANO. When it is selected, `./rtcosmik setup` downloads its files and
builds its engines, in the container, with the GPU, with:

```bash
scripts/bash/fetch_fah.sh     # --calib-images DIR: calibrate the engines on your own images
```

This writes into `weights/fah/` (`fah_dir`) FAH-S, its contact head, its hand
detector and its hand verifier, from a pinned revision, each checked against its sha256; SAM 3D
Body's model configuration, which this repository carries
(`src/rtcosmik/hands/third_party/`); and MHR's body model, from MHR's release.
It then builds FAH's two TensorRT engines for this GPU, in
`weights/fah/weights/trt/`, in a few minutes: their fp16 conversion is
calibrated on frames of the COMFI sample (`scripts/bash/fetch_sample.sh`), or
on the images with hands of `--calib-images DIR`. The conversion needs a newer
PyTorch than the pipeline's, so it runs in an environment of its own in the
image, `/opt/fah-build`, with the pipeline's TensorRT. The engines are kept
while they match the weights, TensorRT and the GPU; after a change, running
the script again rebuilds them. Without them, `hand_estimator = "fah"` is
refused at startup, naming this script.

The FAH weights, and the engines built from them, are for research and
non-commercial use only ([FAH's weights licence](https://github.com/noahcao/FAH/blob/4c0902aab99edc3d2d20f0faa95b255783dd3913/WEIGHTS_LICENSE)).
SAM 3D Body's configuration comes under the SAM License
(`src/rtcosmik/hands/third_party/LICENSE.sam`), MHR under the Apache License 2.0.

### Inverse kinematics solver

```bash
python3 scripts/python/core/run_ocp_codegen.py --backend acados --profile realtime
```

`./rtcosmik setup` runs it for the solver and the profile of `settings.py`, when
the present one no longer matches. Only needed for the default moving-horizon
inverse kinematics. By itself the script generates the
solver of every preset (their horizons differ); setup, with `--preset`, the one
of `settings.py`. One generated solver serves every person; regenerate it after
changing what it is built from.
See [Inverse kinematics](inverse-kinematics.md).

## Checking the installation

```bash
python3 -m pytest tests/unit -q                           # seconds; camera hardware tests are skipped
python3 scripts/python/core/run_ocp_codegen.py --check    # is the solver up to date?
docker/check.sh --cpu                                   # builds and checks without CUDA
docker/check.sh --gpu                                   # also runs videos and the ROS replay
```

With no mode, `docker/check.sh` selects GPU mode when `nvidia-smi` detects a
GPU, otherwise CPU mode. `--gpu` requires working GPU access in the container;
it does not fall back to CPU. Use `--no-build` to check an existing image, and
`RTCOSMIK_IMAGE` to select a tag other than `rt-cosmik:latest`.

Both modes check Python/native bindings, unit tests, solver generation and
manifests, and check the viewer: its page, with a posed human, is served on this
computer only. When the overlay is
mounted, both also build it, import the bridge and inspect its launch arguments.
GPU mode additionally checks PyTorch, TensorRT and ONNX Runtime CUDA inference,
processes the sample videos, compares the results with motion capture, and
checks that the ROS replay publishes finite joint states with advancing timestamps.
The ROS check uses a private source copy and temporary settings, preserving
the checkout's scaled URDF and recording preferences.

Logs and `summary.txt` are written under `output/docker-check/`. The launcher
hands generated files back to the calling user, and the check verifies ownership.
GPU-dependent checks are explicitly marked `SKIP` in CPU mode; a missing overlay is also
reported as `SKIP`. Any failed check returns a nonzero exit status. A CPU pass
therefore validates the CPU checks and does not claim an end-to-end inference pass.
Viewing a replay of saved results (`compare_to_mocap.py --viewer`) does not require CUDA.

Then run the [sample trial](getting-started.md).

## Troubleshooting

| Message or symptom | What to do |
|---|---|
| `No '<model>' detector engine for <N> camera(s)` | Run `./rtcosmik setup`; or build that one alone, as the message says. |
| `The generated acados OCP in ... does not match the current configuration` | A setting the solver is built from changed (it lists which). Run `./rtcosmik setup`. |
| `Camera(s) [...] requested but not attached` | Check the cables and `v4l2-ctl --list-devices`, or request the cameras you have with `--cameras`. See [Live capture](live.md#which-cameras-are-used). |
| `Camera(s) [...] requested but not available` | Another program is using the camera: close it. `fuser -v /dev/video<n>`, on the computer rather than in the container, finds it. |
| The viewer page does not load | Use the URL the run prints: its port moves up from 8080 when taken. From another computer, forward it over SSH (`ssh -L 8080:127.0.0.1:8080 <this computer>`): the viewer is served on this computer only. |
| OpenCV windows do not open from Docker | On the host, `echo $DISPLAY` must be set, and `xhost +si:localuser:root` lets the container draw. |
| `ImportError` on `pinocchio.casadi` | Pinocchio was built without CasADi support, or a pip CasADi wheel shadows the one it was built with. |
