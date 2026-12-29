# Quick start

No cameras needed: this runs RT-COSMIK on a 20-second recording from the
[COMFI dataset](https://doi.org/10.5281/zenodo.17223909), someone welding with a
Franka robot, filmed by four cameras.

You need Linux, an NVIDIA GPU, [Docker](https://docs.docker.com/engine/install/)
and the
[NVIDIA Container Toolkit](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/latest/install-guide.html).
The Docker image holds everything else. To install without Docker, see
[Installation](installation.md).

## 1. Get the code and start the container

```bash
git clone https://github.com/Gepetto/rt-cosmik.git
cd rt-cosmik
docker/run.sh
```

The first run builds the image, which can take around an hour: it compiles
CasADi, Pinocchio and acados. After that, `docker/run.sh` opens a shell in the
container within seconds, with your checkout at `/root/workspace/rt-cosmik`. VS
Code users can use **Dev Containers: Reopen in Container** instead.

## 2. Download the models and generate the solver

Once, inside the container:

```bash
./rtcosmik setup
```

It prepares what [`settings.py`](configuration.md) selects, here the defaults. It
downloads the network weights and builds the TensorRT engines for
this GPU: the detector's, for each camera count and for tiled detection, and
NLF's. For the hands it downloads FAH, whose weights are for non-commercial use only,
and the sample, and builds FAH's engines, in a few minutes (`hand_estimator = None` in
`settings.py` skips them). It then generates and compiles the inverse kinematics solver. Run it again after changing `settings.py`: what is
ready is kept.

## 3. Run the sample

```bash
./rtcosmik sample
./rtcosmik offline \
    --dataset data/comfi_sample --participant 2112 --task RobotWelding
```

Open the URL it prints, <http://127.0.0.1:8080>, to watch the
reconstruction: the body in 3D, in the room it was recorded in, with the
cameras and their images, the table, and the robot moving as it was recorded;
the joint angles and the REBA score plotted; a slider and a play button to go
back through the run. Run from a terminal, the viewer stays open at the end
until Enter. From another computer, forward its port over SSH:
`ssh -L 8080:127.0.0.1:8080 <this computer>`. The results are written to
`output/2112/RobotWelding/4cam_mhe_acados/`:

| File | Contents |
|---|---|
| `joint_angles.csv` | One row per frame: pelvis position (m) and orientation (quaternion), then the 36 joint angles (rad), with names such as `Right_Knee_Flexion_Extension[rad]` |
| `markers.csv` | The fused 3D landmarks (m), in the world frame |
| `reba.csv` | One row per frame: the posture REBA score and its parts |
| `run_info.json` | The configuration of the run and the person's calibrated model |

Their columns, units and frames are described in
[Outputs and the human model](outputs.md).

## 4. Compare with motion capture

The sample includes the marker-based reference of the same trial:

```bash
./rtcosmik compare \
    --reference data/comfi_sample/mocap/aligned/2112/RobotWelding \
    rt-cosmik=output/2112/RobotWelding/4cam_mhe_acados \
    --plots output/2112/eval
```

It prints the error of every joint angle and marker (about 9° and 80 mm on
average on this trial, whose supplied camera poses are 2 to 4 cm off:
[Accuracy](accuracy.md)) and draws them in `output/2112/eval/`. Comparisons of
several runs, and processing of whole datasets, are covered in
[Recorded data and evaluation](offline.md).

## Next

- [Your own cameras](own-cameras.md): calibrate a rig and run live.
- [Hands and fingers](hands.md): what the fingers need, and what they do badly.
- [Overview](overview.md): what each stage of the pipeline does.
