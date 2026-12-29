#!/usr/bin/env python3
import sys
from pathlib import Path

SRC_ROOT = Path(__file__).resolve().parents[3] / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))
import argparse
import logging
from multiprocessing import set_start_method

from rtcosmik.config_loader import settings
from rtcosmik.pipeline.live_session import LiveSession
from rtcosmik.pipeline.offline_run import OfflineRun
from rtcosmik.utils.dataset import (
    TRIAL_CLI_EPILOG, add_trial_arguments, load_subject, load_trial, run_variant)
from rtcosmik.viewer.async_display import AsyncDisplay
from rtcosmik.viewer.comfi_scene import TrialAssets
from rtcosmik.viewer.live_view import LiveView
from rtcosmik.viewer.page import keep_open, start_page
from rtcosmik.viewer.run_view import RunView

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    force=True
)

LOGGER = logging.getLogger(__name__)

# The most camera images a second the live viewer is sent: they are most of
# its data (about 32 kB each). The rest is sent for every frame.
LIVE_IMAGES_PER_S = 10


def _run_view(calibration, args):
    """The viewer's page for this run. A dataset trial is drawn in the room it
    was recorded in (settings.viewer_scene); anything else, or a room that
    cannot be resolved, is the bare scene."""
    assets = None
    if settings.viewer_scene and args.dataset:
        try:
            assets = TrialAssets.resolve(args.dataset, args.participant, args.task)
        except Exception as exc:
            LOGGER.warning("[VIZ] room not drawn (%s: %s)", type(exc).__name__, exc)
    return RunView(settings.joint_angles_names, settings.fs, calibration, assets)


def run_live(args):
    """A live run, shown on the viewer's page and driven by the terminal's keys;
    returns the program's exit status.

    ``--replay`` plays recordings in the cameras' place, at their own frame rate:
    it shows whether the pipeline keeps up. The rest of the run is the same, but
    not what cameras do of their own: files are always ready, and in step.
    """
    try:
        # --cam-params and --subject are the recording's own, for a replay.
        session = LiveSession(settings, args.cam_params or settings.cam_calib_path, args.cameras,
                              subject=load_subject(args.subject), replay=args.replay,
                              logger=LOGGER)
    except KeyboardInterrupt:
        LOGGER.info("[STOP] stopped while loading")
        return 0
    except (FileNotFoundError, RuntimeError) as exc:
        LOGGER.error("[ERR] %s", exc)
        return 1
    view = start_page(lambda: LiveView(session.calibration, LIVE_IMAGES_PER_S,
                                       worn_matrix=session.worn_matrix), LOGGER)
    keys = {"s": lambda: session.record(True), "q": lambda: session.record(False),
            "c": session.recalibrate}
    if sys.stdin.isatty():
        LOGGER.info("[KEY] press 's' to start recording, 'q' to stop, "
                    "'c' to recalibrate for a new person, Ctrl-C to quit")

    # Drawn on the display thread, which drops frames when it falls behind: a
    # slow viewer never holds up the estimate, nor does one that fails or stops
    # answering. A calibration, which draws the person from the model it scaled,
    # is never dropped.
    with AsyncDisplay(enabled=view is not None, logger=LOGGER) as display:
        status = session.run(lambda frame: display.submit(
            lambda: view.show(frame.result, frame.images, frame.captured, frame.worn, frame.marker),
            keep=frame.result.calibrated_model is not None), keys)
    if view is not None:
        view.close()
    return status


def run_offline(args):
    """One recorded trial, every frame of it, shown on the viewer's page; returns the
    program's exit status."""
    try:
        trial = load_trial(args)
    except FileNotFoundError as exc:
        LOGGER.error("[ERR] %s", exc)
        return 1
    if settings.worn_camera is not None:
        LOGGER.warning("[WORN] the worn camera %d is used in live runs only (--online, "
                       "--replay): not here", settings.worn_camera)
    view = start_page(lambda: _run_view(trial.calibration, args), LOGGER)
    try:
        run = OfflineRun(settings, trial.calibration, trial.videos, load_subject(trial.subject),
                         out_dir=None if args.no_save else trial.out_dir, landmarks=args.landmarks,
                         about={"participant": args.participant, "task": args.task,
                                "variant": run_variant(args.cameras, args.landmarks)},
                         logger=LOGGER)
    except KeyboardInterrupt:
        LOGGER.info("[STOP] stopped while loading")
        return 130
    except (FileNotFoundError, RuntimeError) as exc:
        LOGGER.error("[ERR] %s", exc)
        return 1

    # Drawn on the display thread, as a live run: a viewer that fails or stops
    # answering is left behind, and the run goes on.
    with AsyncDisplay(enabled=view is not None, logger=LOGGER) as display:
        status = run.run(lambda index, result, images: display.submit(
            lambda: view.show(index, result, images), keep=result.calibrated_model is not None))
    if display.enabled:
        view.draw_plots()       # of the whole run
    if view is not None:
        # After a complete run, from a terminal, the viewer stays open until Enter.
        if status == 0:
            keep_open(view)
        view.close()
    return status


if __name__ == "__main__":
    p = argparse.ArgumentParser(
        description="Run the RT-COSMIK pipeline live, or offline over one recorded trial.",
        epilog=TRIAL_CLI_EPILOG + "\nSweep trials with a shell loop; there is no separate batch script.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    p.add_argument("--replay", default=None, metavar="DIR",
                   help="run the ONLINE path against recordings in DIR "
                        "(camera_<id>.mp4), paced as if live")
    p.add_argument("--online", action="store_true",
                   help="Capture from live cameras instead of video files")
    add_trial_arguments(p)
    p.add_argument("--landmarks", default=None, metavar="DIR",
                   help="offline only: replay the landmarks another pose estimator "
                        "computed for this trial (camera_<id>.npz in DIR, one per "
                        "--cameras id; docs/howto/pose-estimator.md) instead of running the "
                        "pose estimator of the settings")
    p.add_argument("--no-save", action="store_true", help="Visualise only, write no CSV files")
    args = p.parse_args()
    if args.landmarks and (args.online or args.replay):
        p.error("--landmarks replays an offline run's landmarks; it does not apply with "
                "--online or --replay")

    if args.online:
        set_start_method('spawn')
        sys.exit(run_live(args))
    sys.exit(run_offline(args))
