"""Your RT-COSMIK settings.

Every setting is below, with what it does and its default. To change one,
remove the "# " in front of it (Ctrl+/ in most editors) and edit the value;
the lines you leave commented keep their default. RT-COSMIK checks this file
when it starts: it stops on a misspelled setting or a value it does not accept,
and otherwise says which settings differ from their default.

After a change, run ./rtcosmik setup: it prepares the models and the solver the
settings below select, and keeps what is ready. Every command reads this file.

docs/configuration.md explains the settings further. Another file written the
same way can be used for a run: point RTCOSMIK_SETTINGS_PATH at it.
"""
from rtcosmik.config_loader import DefaultSettings


class Settings(DefaultSettings):

    ### PRESET #################################################################
    ### Settings chosen together for a machine; a line you uncomment below still
    ### wins over the preset. Measured with four cameras at 40 fps on an RTX 4500
    ### Ada and on 36 COMFI trials (docs/throughput.md, "Presets"):
    ###   "budget": the default and the fastest, the one to use with the hands:
    ###     detection_trigger = "when_lost" and N = 2; 124 frame sets per second,
    ###     the same joint angles, 15-25 % more jitter from frame to frame. With
    ###     hands, hand_boxes = "body": no hand detector.
    ###   "standard": the detector on every frame and N = 10; 58 frame sets per
    ###     second without hands; with them it does not keep up.
    # preset = "budget"                 # "budget" or "standard"

    ### EACH SESSION ###########################################################
    ### The name of the live recording: it is saved in output/<no_trial>/, and the
    ### next recording with the same name overwrites it. Offline runs save in
    ### output/<participant>/<task>/, or in --out.
    # no_trial = "test"
    ### The person in front of the cameras, to scale the model. Live runs only:
    ### offline runs read the participant's from the dataset (--subject).
    # human_height = 1.80               # m, 0.5 to 2.5
    # human_weight = 70.0               # kg
    # human_gender = "m"                # "m" or "f"

    ### CAMERAS ################################################################
    ### The cameras to use, by calibration id (camera_<id>: the /dev/video number
    ### each was calibrated as, found again by USB port), in order; the first with
    ### a world pose is the reference of the triangulated points. Each must be
    ### calibrated. --cameras overrides it.
    # cameras = (0, 2, 4, 6)
    ### A camera the person wears on the head, by its calibration id too, not one
    ### of the above: one more view of the hands, in live runs (docs/live.md, "A
    ### worn camera"). Needs hand_estimator, and the wand's marker lying in the scene.
    # worn_camera = None                # None, or its id, such as 4
    ### The frame rate. The moving-horizon solver is generated for it: run
    ### ./rtcosmik setup after changing it.
    # fs = 40                           # Hz
    ### The image the cameras stream: its size, and its format.
    # width = 1280
    # height = 720
    # fourcc = "MJPG"                   # "MJPG" or raw "YUYV"
    ### The calibration of live runs; --cam-params overrides it.
    # cam_calib_path = None             # None: <checkout>/config/cam_params

    ### RECORDING ##############################################################
    ### What live runs save: each camera's video, and the CSV files of the
    ### landmarks, the joint angles and the posture REBA (offline runs always save
    ### their CSV files, unless --no-save).
    # SAVE_VID = True                   # True or False
    # SAVE_CSV = True                   # True or False
    ### Live runs write the CSV files from the start; with record_on_start =
    ### False, "s" starts and "q" stops them. The videos cover the whole session
    ### either way. With ROS, the service /rtcosmik/record does it.
    # record_on_start = True            # True or False
    ### Where everything is saved, and the live recording's folder in it.
    # output_dir = None                 # None: <checkout>/output
    # SAVE_DIR = None                   # None: output_dir/no_trial

    ### VIEWER #################################################################
    ### Offline replays of a dataset trial draw the room around the body: floor,
    ### cameras, and for COMFI's robot tasks the table and the robot. Whatever the
    ### dataset does not provide is left out; live runs show the cameras and the
    ### body, without the room.
    # viewer_scene = True               # True or False

    ### CALIBRATION ############################################################
    ### The checkerboard and the wand of scripts/python/calibration.
    # checkerboard_rows = 6             # inner corners: squares - 1
    # checkerboard_columns = 7          # inner corners: squares - 1
    # checkerboard_square_size = 0.108  # m
    # wand_marker_size = 0.176          # m, side of the wand's ArUco marker
    # wand_tip_offset = (0.0, 0.271, 0.0)  # m, the wand's tip in the marker's frame
    ### The id of the wand's marker, 0 to 49: any other 4x4 marker in view is
    ### ignored. None: the wand is the only one in view, whatever its id.
    # wand_marker_id = 20               # 0 to 49, or None

    ### PERSON DETECTION #######################################################
    ### The detector: run ./rtcosmik setup after changing it.
    # yolo_model = "yolov10n"           # or "yolo11n", "yolo26n"
    # yolo_conf = 0.2                   # minimum detection confidence, 0 to 1
    ### The detector's image size, in pixels, a multiple of 32. The engines are
    ### built for it: run ./rtcosmik setup after changing it.
    # yolo_imgsz = 640
    ### "tiled": all the views shrunk into one image of yolo_tiled_imgsz (height,
    ### width, multiples of 32), one detector call, for 2 to 4 cameras (1, 5 or 6
    ### are detected per view); or "per_view".
    # detection_mode = "tiled"          # "tiled" or "per_view"
    # yolo_tiled_imgsz = (736, 1280)
    ### "every_frame"; or "when_lost": the detector on the first frame and when a
    ### view loses the person, each view's box following the person's landmarks
    ### of the previous frame in between, for a GPU that cannot keep up otherwise.
    # detection_trigger = "when_lost"   # "when_lost" or "every_frame"
    # yolo_path = None                  # None: weights/yolo/<yolo_model>.engine

    ### POSE ESTIMATION ########################################################
    ### "tensorrt" runs NLF's crop network as a TensorRT engine, at
    ### nlf_engine_path, which ./rtcosmik setup builds for this GPU; "torchscript"
    ### runs the released NLF model, the reference.
    # nlf_backend = "tensorrt"          # "tensorrt" or "torchscript"
    # nlf_path = None                   # None: weights/nlf/nlf_s_multi_0.2.2.torchscript
    # nlf_engine_path = None            # None: nlf_path with the extension .engine
    # cano_path = None                  # None: weights/canonical_verts/smplx.npy
    # device = None                     # None: "cuda:0" with a GPU, else "cpu"
    ### "nlf", or "instanthmr": InstantHMR's landmarks after the same detection,
    ### without uncertainties (the views are averaged, and its detector runs on
    ### every frame, as nothing tells when a view loses the person). Its files: run
    ### ./rtcosmik setup. The weights come under the SAM License;
    ### "medium" is for non-commercial use only.
    # pose_estimator = "nlf"            # "nlf" or "instanthmr"
    # instanthmr_model = "medium-commercial"  # or "medium"
    # instanthmr_dir = None             # None: weights/instanthmr
    ### The hands. "fah": each hand's 21 joints from FAH (FAH-S on TensorRT) in the
    ### views that saw the person, written after the body's in markers.csv. Its
    ### files: run ./rtcosmik setup. The FAH weights are for
    ### non-commercial research only: None, without the hands, uses nothing of FAH.
    # hand_estimator = "fah"            # "fah" or None
    # fah_dir = None                    # None: weights/fah
    ### Where FAH looks for the hands: "detector", with its hand detector; or
    ### "body", in boxes at the end of the body's forearms, without the detector:
    ### about 10 ms less per frame with two cameras, the views agreeing slightly
    ### less, a hand NLF is unsure of in a view not looked for there
    ### (docs/throughput.md, "Presets").
    # hand_boxes = "body"               # "body" or "detector"
    ### How the views' landmarks are combined: "invvar" weights each view by
    ### NLF's inverse variance, "mean" is their plain mean, and "median" their
    ### median per axis, which resists one outlying view out of three or more.
    # fusion = "invvar"                 # "invvar", "mean" or "median"

    ### FILTER #################################################################
    ### "lowpass": a Butterworth filter of order and cutoff_freq; "one_euro": the
    ### One-Euro filter, which ignores them (docs/configuration.md, "Filtering").
    # filter_type = "one_euro"          # "lowpass" or "one_euro"
    # order = 4                         # a whole number, at least 1
    # cutoff_freq = 10                  # Hz: lower is smoother, higher reacts faster
    # one_euro_min_cutoff = 1.0         # Hz, the cutoff at rest
    # one_euro_beta = 5.0               # Hz per m/s, how fast the cutoff rises with speed

    ### INVERSE KINEMATICS #####################################################
    ### "mhe": moving horizon estimation; "sbs": a QP frame by frame.
    # ik_type = "mhe"                   # "mhe" or "sbs"
    ### The moving horizon's solver, "acados" or "fatrop" (the reference acados
    ### is compared with), and its profile: "realtime" bounds the cost of a frame,
    ### "accurate" converges fully. Each is generated apart, for N frames: run
    ### ./rtcosmik setup after changing any of the three.
    # mhe_backend = "acados"            # "acados" or "fatrop"
    # mhe_profile = "realtime"          # "realtime" or "accurate"
    # N = 2                             # frames the horizon fits at once, at least 2
    # cost_weights = [1, 1e-3, 1e-5]    # landmarks, state, acceleration
    ### fatrop only: "c" loads the solver ./rtcosmik setup compiled under the
    ### solvers' folder (acados_export_dir), in fatrop/; "python" runs the CasADi
    ### function directly.
    # ik_code = "c"                     # "c" or "python"
    ### Move a shoulder pinned on a joint limit to its other, equivalent angle
    ### triple (docs/inverse-kinematics.md, "Shoulder branch").
    # shoulder_reseed = True            # True or False
    ### After a gap, restart on the returning frame when the stepped pose misses
    ### the tracked landmarks by more than restart_residual (RMS; None never
    ### restarts), at most once per restart_interval
    ### (docs/inverse-kinematics.md, "Recovery after a gap").
    # restart_residual = 0.020          # m, or None
    # restart_interval = 1.0            # s
    ### Where both backends' generated solvers go (None: <checkout>/ocp;
    ### RTCOSMIK_OCP_DIR wins over it), and acados' installation (None:
    ### ACADOS_SOURCE_DIR).
    # acados_export_dir = None
    # acados_source_dir = None

    ### TRACKED LANDMARKS ######################################################
    ### The landmarks the inverse kinematics fits. Leaving some out needs no
    ### regeneration; lock the joints they alone observe
    ### (docs/inverse-kinematics.md, "Tracking fewer landmarks").
    # keys_to_track_list = [
    #     "RASI", "LASI", "RPSI", "LPSI",
    #     "C7", "T11", "T6", "RSHO", "LSHO", "RELB", "LELB", "RMELB", "LMELB",
    #     "RWRI", "LWRI", "RMWRI", "LMWRI",
    #     "RTHU", "LTHU", "RMID", "LMID", "RPIN", "LPIN",
    #     "RKNE", "LKNE", "RMKNE", "LMKNE", "RANK", "LANK", "RMANK", "LMANK",
    #     "R5MHD", "L5MHD", "RTOE", "LTOE", "RHEE", "LHEE",
    #     "Nose", "Head", "REar", "LEar", "REye", "LEye",
    # ]
    ### Joints held at zero, for landmarks that cannot observe them, such as
    ### ["left_wrist_Z", "left_wrist_X"]: names of
    ### rtcosmik.config_loader.MODEL_JOINTS (docs/inverse-kinematics.md,
    ### "Locking joints").
    # locked_joints = []

    ### Not listed: dt, which is 1 / fs; cosmik_path, this checkout; and
    ### marker_names, nlf_indices and joint_angles_names, which describe the
    ### model (rtcosmik.config_loader.DefaultSettings).
    pass
