from dataclasses import dataclass, field
import os 
from pathlib import Path
from typing import Dict
import torch

@dataclass
class Settings:
    cosmik_path: str = field(init=False)
    device: str = field(default_factory=lambda: "cuda:0" if torch.cuda.is_available() else "cpu")
    
    ### WHERE RESULTS ARE SAVED ###
    #
    # Everything RT-COSMIK writes goes under one folder: <repo>/output
    #
    #   ONLINE runs (--online, recording from live cameras)
    #       -> output/<no_trial>/
    #       Set `no_trial` below to name the run, e.g. no_trial = "pilot_03"
    #       gives output/pilot_03/. Change it between recordings so runs do not
    #       overwrite each other.
    #
    #   OFFLINE runs (processing recorded video)
    #       -> output/<participant>/<task>/      e.g. output/1012/Lifting/
    #       Named automatically from the trial being processed, so results
    #       mirror the dataset layout. Override per run with --out DIR.
    #
    # Each run directory receives joint_angles.csv and markers.csv (and the
    # recorded videos when SAVE_VID is on).

    # Name of the current ONLINE recording. Ignored offline.
    no_trial = "test"

    # Save recorded videos / CSV files during ONLINE runs.
    # (Offline runs always write their CSV files unless --no-save is passed.)
    SAVE_VID: bool = True
    SAVE_CSV: bool = True
    # Recording controls (online runs). The hotkeys toggle live:
    # 's' starts, 'q' stops. record_on_start begins immediately, which
    # is what a headless or scripted run wants.
    record_hotkeys: bool = False
    record_on_start: bool = True

    # Computed automatically in __post_init__ - no need to edit these.
    output_dir: str = field(init=False)  # <repo>/output
    SAVE_DIR: str = field(init=False)    # <repo>/output/<no_trial>, online runs only

    ### CAM PARAMS ###
    fs: int = 40
    dt: float = field(init=False)  # Mark `dt` as excluded from the constructor
    width: int = 1280 # image resolution
    height: int = 720 # image resolution
    fourcc: str = "MJPG" # video codec
    # Which cameras to use, in order. The FIRST one is the reference frame that
    # triangulated 3D points are expressed in before the world transform.
    # Each id must exist in the calibration folder, and a matching detector
    # engine must have been built for this many cameras (see fetch_models.sh).
    # Override per run with: --cameras 0 2
    cameras: tuple = (0, 2, 4, 6)

    ### HUMAN ANTHROPOMETRY ###
    # Used for ONLINE runs. Offline runs read these per participant from the
    # dataset's metadata file instead (--subject), and only fall back to these
    # values when no subject file is given.
    human_height: float = 1.80
    human_weight: float = 70.0 
    human_gender: str = 'm'

    ### VIEWER ###
    # Offline replays of a dataset trial (--dataset/--participant/--task) draw
    # the room around the estimated body: floor, cameras, and for COMFI's robot
    # tasks the table and the Franka Panda in its recorded state. Whatever the
    # dataset does not provide is left out, and live runs show the body alone.
    viewer_scene: bool = True

    ### CALIB ###
    cam_calib_path: str = field(init=False) # relative path to the camera calibration file
    # Calibration hardware (scripts/python/calibration)
    checkerboard_rows: int = 6  # inner corners: squares - 1
    checkerboard_columns: int = 7  # inner corners: squares - 1
    checkerboard_square_size: float = 0.108  # m
    wand_marker_size: float = 0.176  # m, side of the wand's ArUco marker
    wand_tip_offset: tuple = (0.0, 0.271, 0.0)  # m, wand tip in the marker's frame

    ### FILTER PARAMS ###
    order: int = 4
    cutoff_freq: float = 10
    filter_type: str = "lowpass"  # or "one_euro", which ignores order and cutoff_freq
    one_euro_min_cutoff: float = 1.0  # Hz, cutoff at rest
    one_euro_beta: float = 0.0  # Hz per (m/s), how fast the cutoff rises with speed

    ### NLF ###
    cano_path: str = field(init=False)
    nlf_path: str = field(init=False)
    nlf_backend: str = "torchscript"  # or "tensorrt" (scripts/python/core/export_nlf_engine.py)
    nlf_engine_path: str = field(init=False)
    nlf_indices = [             # For SMPLX model
        8421, 5727, 8371, 5677, # pelvis: RASI, LASI, RPSI, LPSI 
        5484, 5489, 5500, 6629, 3878, 7040, 4302, 7105, 4369, 7584, 4848, 7457, 4721, # upper: C7, T11, T6,  RSHO, LSHO, RELB, LELB, RMELB, LMELB, RWRI, LWRI, RMWRI, LMWRI
        8079, 5361, 7794, 5058, 8022, 5286,  # hands:  RTHU, LTHU, RMID, LMID, RPIN, LPIN
        6401, 3640, 6407, 3646, 8576, 5882, 8680, 8892, # legs: RKNE, LKNE, RMKNE, LMKNE, RANK, LANK, RMANK, LMANK,
        8474,5780,8463,5770,8635,8846, # feet: R5MHD, L5MHD, RTOE, LTOE, RHEE, LHEE,
        9120,9002,616,6,9929,9448,  # face: Nose, Head, REar, LEar, REye, LEye
    ]

    # How the views' 3D poses are fused: "mean" (unweighted), "invvar" (each
    # view's marker weighted by NLF's inverse variance), "median" (unweighted
    # median) or "wmedian" (median under the inverse-variance weights).
    fusion: str = "mean"

    ### YOLO detector ###
    # Which detector to run. fetch_models.sh downloads all of these and exports
    # a TensorRT engine for whichever is named here.
    #
    # Benchmark the ENGINE, not the checkpoint: the ranking inverts between them.
    # Measured on real 4-camera frames from the dataset (batch 4, imgsz 640):
    #
    #     as .pt          yolo11n  12.5 ms    yolov10n  14.9 ms   (11n faster)
    #     as .engine      yolo11n  15.7 ms    yolov10n  12.7 ms   (10n faster)
    #
    # The pipeline loads engines, so yolov10n is the right default here even
    # though yolo11n wins as a checkpoint.
    yolo_model: str = "yolov10n"
    yolo_path: str = field(init=False)
    yolo_conf = 0.2
    yolo_imgsz = 640
    detection_mode: str = "per_view"  # or "per_view_gpu": the same from the uploaded images; or "tiled": all the views in one detector image
    yolo_tiled_imgsz = (736, 1280)  # (height, width) of the tiled detector image
    # Frames between two detector passes: 1 runs the detector on every frame. Above 1,
    # each view's box between passes is the box of the previous frame's NLF keypoints,
    # scaled and shifted by keypoint_box (width and height factors, then x and y offsets
    # as fractions of the keypoint box); the detector runs again early when a view loses
    # its person or its keypoint box is not usable. keypoint_box is the median relation
    # of the detector box to the keypoint box on the sample participant (2112,
    # RobotWelding, data/comfi_sample), detection on every frame: median IoU 0.90.
    detection_interval: int = 1
    keypoint_box: tuple = (1.16, 1.03, 0.01, 0.0)

    #### IK AND DATA HANDLING ###
    # For whole body model :

    # Joint angle column names. These are the RT-COSMIK standard and match the
    # COMFI dataset exactly, so estimates and reference mocap are directly
    # comparable without renaming anything.
    joint_angles_names = [
                            'Freeflyer_X[m]', 'Freeflyer_Y[m]', 'Freeflyer_Z[m]', 'Freeflyer_quaternion_X', 'Freeflyer_quaternion_Y', 'Freeflyer_quaternion_Z', 'Freeflyer_quaternion_W',
                            'Left_Hip_Flexion_Extension[rad]', 'Left_Hip_Abduction_Adduction[rad]', 'Left_Hip_Internal_External_Rotation[rad]', 'Left_Knee_Flexion_Extension[rad]', 'Left_Ankle_Plantarflexion_Dorsiflexion[rad]', 'Left_Ankle_Inversion_Eversion[rad]',
                            'Lumbar_Flexion_Extension[rad]', 'Lumbar_Lateral_Bending[rad]',
                            'Thoracic_Flexion_Extension[rad]', 'Thoracic_Lateral_Bending[rad]', 'Thoracic_Internal_External_Rotation[rad]',
                            'Left_Clavicle_Elevation_Depression[rad]',
                            'Left_Shoulder_Flexion_Extension[rad]', 'Left_Shoulder_Abduction_Adduction[rad]', 'Left_Shoulder_Internal_External_Rotation[rad]', 'Left_Elbow_Flexion_Extension[rad]', 'Left_Elbow_Pronation_Supination[rad]', 'Left_Wrist_Flexion_Extension[rad]', 'Left_Wrist_Radial_Ulnar_Deviation[rad]',
                            'Cervical_Flexion_Extension[rad]', 'Cervical_Lateral_Bending[rad]', 'Cervical_Internal_External_Rotation[rad]',
                            'Right_Clavicle_Elevation_Depression[rad]',
                            'Right_Shoulder_Flexion_Extension[rad]', 'Right_Shoulder_Abduction_Adduction[rad]', 'Right_Shoulder_Internal_External_Rotation[rad]', 'Right_Elbow_Flexion_Extension[rad]', 'Right_Elbow_Pronation_Supination[rad]', 'Right_Wrist_Flexion_Extension[rad]', 'Right_Wrist_Radial_Ulnar_Deviation[rad]',
                            'Right_Hip_Flexion_Extension[rad]', 'Right_Hip_Abduction_Adduction[rad]', 'Right_Hip_Internal_External_Rotation[rad]', 'Right_Knee_Flexion_Extension[rad]', 'Right_Ankle_Plantarflexion_Dorsiflexion[rad]', 'Right_Ankle_Inversion_Eversion[rad]']

    # Ik type
    ik_type: str ="mhe" # either "mhe" for SWIKA or "sbs" for sample by sample qp
    # fatrop only: "python" runs the CasADi function directly, "c" loads the
    # pre-compiled OCP from <repo>/ocp/fatrop (see run_ocp_codegen.py).
    ik_code: str = "c"

    # if ik_type = "mhe"
    mhe_backend: str = "acados" # solver backend: "fatrop" (validated reference) or "acados"
    # Speed/accuracy trade. "realtime" bounds the per-frame cost (acados uses
    # one real-time iteration per frame); "accurate" converges fully. Each is a
    # separate generated artefact -- run run_ocp_codegen.py after changing this.
    # Measured numbers are in rtcosmik.ik.ocp_model.SOLVER_PROFILES.
    mhe_profile: str = "realtime" # or "accurate"
    cost_weights: list = field(default_factory=lambda: [1, 1e-3, 1e-5])
    N: int = 10 # number of time steps
    # acados only: where generated C code/.so/.json go (default: <repo>/ocp,
    # RTCOSMIK_OCP_DIR overrides it),
    # and the acados install dir (default: read from the ACADOS_SOURCE_DIR env var).
    acados_export_dir: str = None
    acados_source_dir: str = None

    # MARKER SET 
    marker_names: list = field(default_factory=lambda: [
           "RASI", "LASI", "RPSI", "LPSI",
           "C7", "T11", "T6", "RSHO", "LSHO", "RELB", "LELB", "RMELB", "LMELB", "RWRI", "LWRI", "RMWRI", "LMWRI",
           "RTHU", "LTHU", "RMID", "LMID", "RPIN", "LPIN",
           "RKNE", "LKNE", "RMKNE", "LMKNE", "RANK", "LANK", "RMANK", "LMANK",
           "R5MHD", "L5MHD", "RTOE", "LTOE", "RHEE", "LHEE", 
           "Nose", "Head", "REar", "LEar", "REye", "LEye",
           ])
    
    keys_to_track_list: list = field(default_factory=lambda: [
           "RASI", "LASI", "RPSI", "LPSI",
           "C7", "T11", "T6", "RSHO", "LSHO", "RELB", "LELB", "RMELB", "LMELB", "RWRI", "LWRI", "RMWRI", "LMWRI",
           "RTHU", "LTHU", "RMID", "LMID", "RPIN", "LPIN",
           "RKNE", "LKNE", "RMKNE", "LMKNE", "RANK", "LANK", "RMANK", "LMANK",
           "R5MHD", "L5MHD", "RTOE", "LTOE", "RHEE", "LHEE", 
           "Nose", "Head", "REar", "LEar", "REye", "LEye",
    ])

    ### EVALUATION ###
    # The marker set fitted by the IK: "nlf" (all markers), "parity" or "mocap".
    marker_set: str = "nlf"
    # True reproduces the TII paper evaluation: it overrides the filter, the
    # horizon, the NLF vertices and the marker set with the values in `paper`.
    paper_evaluation: bool = True
    paper: dict = field(default_factory=lambda: {
        "filter_type": "one_euro", "one_euro_min_cutoff": 2.0, "one_euro_beta": 15.0,
        "order": 4, "cutoff_freq": 5,    # the submitted Butterworth, used when filter_type is "lowpass"
        "N": 7, "marker_set": "parity",
        "landmark_map": "out_of_fold",   # or "submitted", only to reproduce the manuscript
        "clock_offset": "per_trial",     # config/clock_offsets.json, or a number of frames
        "reba_hold_s": 0.5,              # a peak posture is one the estimate holds this long
        "nlf_indices": [   # fitted to mocap; pelvis, hands and face hand-picked
            8421, 5727, 8371, 5677,
            3353, 5489, 5500, 6629, 3878, 7075, 4524, 7035, 4370, 7423, 4687, 7409, 4721,
            8079, 5361, 7794, 5058, 8022, 5286,
            6403, 3639, 6539, 3781, 8629, 8896, 8680, 5753,
            8610, 5898, 8584, 5890, 8634, 8848,
            9120, 9002, 616, 6, 9929, 9448,
        ],
    })
    # OpenCap LabValidation evaluation (rtcosmik.paper.opencap): what differs from COMFI.
    opencap: dict = field(default_factory=lambda: {
        "fs": 60, "width": 720, "height": 1280,   # native video rate, portrait images
        "clock_offset": 0,                        # frames; the reference is sampled on the video clock
        "max_lag_s": 0.2,                         # alignment search; half a gait cycle is 0.5 s
        # The released clips are cut at key frames, each camera on its own: the cameras
        # are synchronised on their landmarks and the video clock set on the mocap's.
        "sync_margin_frames": (60, 24),           # read before and after each clip
        "max_camera_lag_frames": 14,              # key frames are 12 frames apart
        "clock_search_s": (-0.5, 1.0),            # around the clip's nominal start
        # A view whose landmarks sit this far (m) from the cameras' median holds a
        # bystander: it is replayed as a view that saw nobody.
        "far_view_m": 1.0,
        "marker_set": "parity",                   # the estimate's; the reference tracks "opencap_mocap"
    })
    locked_joints: list = field(init=False)  # set from marker_set

    def __post_init__(self):
        # Use Pathlib for better path handling
        self.cosmik_path = str(Path(__file__).parent.resolve())
        self.cam_calib_path = str(Path(self.cosmik_path) / "config/cam_params")
        self.output_dir = str(Path(self.cosmik_path) / "output")
        self.SAVE_DIR = str(Path(self.output_dir) / self.no_trial)
        self.cano_path = str(Path(self.cosmik_path) / "weights/canonical_verts/smplx.npy")
        self.nlf_path = str(Path(self.cosmik_path) / "weights/nlf/nlf_s_multi_0.2.2.torchscript")
        self.nlf_engine_path = str(Path(self.nlf_path).with_suffix(".fp16.engine"))
        self.yolo_path = str(Path(self.cosmik_path) / "weights" / "yolo"
                             / f"{self.yolo_model}.engine")
        self.dt = 1 / self.fs
        from rtcosmik.marker_sets import apply_evaluation
        apply_evaluation(self)
