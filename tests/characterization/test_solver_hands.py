"""HumanSolver with hands (``hands=True``): the fingers fitted to the hand
markers of the frames that saw the hand, a hand not seen held, the body's
configuration returned as without hands.

Run on the fixture's first frame, held still, with hand markers placed by the
model itself, by every IK: the acados MHE and the compiled fatrop MHE on their
generated OCPs (run_ocp_codegen.py with hands on), never regenerated here; the
fatrop MHE's CasADi function; the sample-by-sample IK.
"""
import copy
import json
import os

import numpy as np
import pinocchio as pin
import pytest

from replay import fixture_dir

from rtcosmik.hands.placement import WRIST_LANDMARKS
from rtcosmik.hands.stream import HAND_MARKERS
from rtcosmik.hands.touch import NO_TOUCH, Touch
from rtcosmik.human_model.hand_chain import HAND_JOINTS, _palm_frame, joint_indices
from rtcosmik.ik import ocp_model
from rtcosmik.pipeline import hand_fit, solver as solver_module
from rtcosmik.pipeline.solver import HumanSolver

#: Frames to settle on (2 s at 40 fps): the distal joints, each placed by one
#: marker, are the slowest.
FRAMES = 80
#: How close the fingers come to a still hand, in degrees, by IK. fatrop stops
#: once the cost's gradient is within its tolerance (tol 1e-4), and a distal
#: joint moves its one marker 2 cm per radian: 3.75 deg off at most, for good
#: (median 0.27 deg).
TOLERANCE_DEG = {"mhe-acados": 1.0, "mhe-fatrop-c": 4.0, "mhe-fatrop-python": 4.0, "sbs": 1.0}
#: Frames a hand takes to weigh fully once seen, and nothing once lost (0.4 s).
LOST = 16


@pytest.fixture(params=[("mhe", "acados", "c"), ("mhe", "fatrop", "c"), ("mhe", "fatrop", "python"),
                        ("sbs", "fatrop", "python")],
                ids=["mhe-acados", "mhe-fatrop-c", "mhe-fatrop-python", "sbs"])
def subject_and_frame(request, monkeypatch):
    from rtcosmik.config_loader import settings
    request.node.tolerance = TOLERANCE_DEG[request.node.callspec.id]
    configured = copy.copy(settings)
    configured.ik_type, configured.mhe_backend, configured.ik_code = request.param
    if configured.ik_type == "mhe" and configured.ik_code == "c":
        for hands in (False, True):
            directory = ocp_model.backend_dir(configured.mhe_backend, configured, hands=hands)
            if not os.path.isfile(os.path.join(directory, ocp_model.MANIFEST_NAME)):
                pytest.skip(f"no generated acados OCP in {directory}; run run_ocp_codegen.py")
    directory = fixture_dir()
    if not (directory / "reference.npz").is_file():
        pytest.skip(f"no fixture and reference in {directory}; see test_pipeline_characterization.py")
    real = solver_module.RT_SWIKA_ACADOS

    def without_regeneration(*args, build=True, **kwargs):
        assert not build, "the test must reuse the generated acados OCPs"
        return real(*args, build=build, **kwargs)
    monkeypatch.setattr(solver_module, "RT_SWIKA_ACADOS", without_regeneration)

    class CompiledOnly(solver_module.RT_SWIKA_FATROP):
        def __init__(self, *args, code="python", node_weights=False, **kwargs):
            assert code == "c" or not node_weights, "the hands' fatrop OCP must be the compiled one"
            super().__init__(*args, code=code, node_weights=node_weights, **kwargs)
    if configured.ik_code == "c":
        monkeypatch.setattr(solver_module, "RT_SWIKA_FATROP", CompiledOnly)
    subject = json.loads((directory / "meta.json").read_text())["subject"]
    with np.load(directory / "reference.npz") as data:
        markers = data["markers"][0]
    return (configured, subject), dict(zip(settings.marker_names, markers))


def _solver(subject, hands):
    configured, subject = subject
    return HumanSolver(configured, gender=subject["gender"], height=subject["height"],
                       weight=subject["weight"], hands=hands)


def _fingers(solver, seed):
    """Finger angles well within their limits."""
    iq = joint_indices(solver.hand_model, HAND_JOINTS)[0]
    lower, upper = solver.hand_model.lowerPositionLimit[iq], solver.hand_model.upperPositionLimit[iq]
    return np.random.default_rng(seed).uniform(0.75 * lower + 0.25 * upper, 0.25 * lower + 0.75 * upper)


def _hand_markers(solver, q, fingers):
    """Where the hand markers are with the body in ``q`` and the fingers at ``fingers``."""
    model = solver.hand_model
    full = pin.neutral(model)
    full[joint_indices(model, list(solver.model.names)[1:])[0]] = q
    full[joint_indices(model, HAND_JOINTS)[0]] = fingers
    data = model.createData()
    pin.framesForwardKinematics(model, data, full)
    return {name: data.oMf[model.getFrameId(name)].translation.copy() for name in HAND_MARKERS}


def test_the_fingers_follow_the_hands_and_the_body_stays_the_bodys(subject_and_frame, request):
    subject, frame = subject_and_frame
    alone, solver = _solver(subject, hands=False), _solver(subject, hands=True)
    q = solver.solve(frame)
    assert np.array_equal(q, alone.solve(frame))
    assert len(q) == solver.model.nq and np.array_equal(solver.fingers, np.zeros(len(HAND_JOINTS)))
    # Drawn with its fingers: each hand's mesh made a palm and 14 or 15 bones.
    assert alone.hand_visual_model is None
    assert solver.hand_visual_model.ngeoms == solver.visual_model.ngeoms - 2 + 2 * 16
    fingers = _fingers(solver, 0)
    seen = {**frame, **_hand_markers(solver, q, fingers)}
    for _ in range(FRAMES):
        q, q_alone = solver.solve(seen), alone.solve(frame)
    assert np.degrees(np.abs(solver.fingers - fingers)).max() < request.node.tolerance
    assert len(q) == solver.model.nq
    assert np.degrees(np.abs(q[7:] - q_alone[7:])).max() < 0.5


def test_a_thumb_close_to_the_palm_is_followed(subject_and_frame, request):
    # The hand estimator's thumbs are about 25 deg out of the palm, the chain's
    # at 0 is 48: the CMC abduction goes well below 0.
    subject, frame = subject_and_frame
    solver = _solver(subject, hands=True)
    q = solver.solve(frame)
    fingers = _fingers(solver, 3)
    fingers[[name.endswith("thumb_cmc_X") for name in HAND_JOINTS]] = np.radians(-25)
    seen = {**frame, **_hand_markers(solver, q, fingers)}
    for _ in range(FRAMES + 40):    # a little finger is still 1 deg off after FRAMES
        solver.solve(seen)
    assert np.degrees(np.abs(solver.fingers - fingers)).max() < request.node.tolerance


def test_a_hand_no_frame_of_the_horizon_saw_keeps_its_fingers(subject_and_frame, request):
    # A hand just lost is eased out, and the MHE still estimates one its older
    # nodes have; then its fingers are held.
    subject, frame = subject_and_frame
    solver = _solver(subject, hands=True)
    q = solver.solve(frame)
    first, then = _fingers(solver, 1), _fingers(solver, 2)
    for _ in range(FRAMES):
        solver.solve({**frame, **_hand_markers(solver, q, first)})
    left = {name: xyz for name, xyz in _hand_markers(solver, q, then).items() if name[0] == "L"}
    for k in range(1, FRAMES + 1):             # the right hand gone, the left hand moved
        solver.solve({**frame, **left})
        if k == LOST + solver.settings.N:
            held = solver.fingers.copy()
    right = np.arange(len(HAND_JOINTS)) < len(HAND_JOINTS) // 2
    assert np.array_equal(solver.fingers[right], held[right])
    assert np.degrees(np.abs(solver.fingers[~right] - then[~right])).max() < request.node.tolerance


def test_a_hand_drawn_small_is_fitted_at_the_models_size_where_it_was_seen(subject_and_frame, request):
    # The hand estimator draws a hand about 0.7 of a real one's size, and the body,
    # moved onto it, may still have its wrist 3 cm away: the model's hand goes where
    # the hand was seen, and its fingers come back, held a little by the body.
    subject, frame = subject_and_frame
    solver = _solver(subject, hands=True)
    q = solver.solve(frame)
    fingers = _fingers(solver, 3)
    placed = _hand_markers(solver, q, fingers)
    drawn = {}
    for side in "RL":
        names = [name for name in HAND_MARKERS if name[0] == side]
        hand = np.array([placed[name] for name in names])
        drawn.update(zip(names, hand[0] + np.array([0.03, 0.0, 0.0]) + 0.7 * (hand - hand[0])))
    for _ in range(FRAMES):
        q = solver.solve({**frame, **drawn})
    assert np.degrees(np.abs(solver.fingers - fingers)).max() < 10
    reached = _hand_markers(solver, q, solver.fingers)
    for wrist in ("RHAND_WRIST", "LHAND_WRIST"):
        assert np.linalg.norm(reached[wrist] - drawn[wrist]) < 0.01


def test_a_thumb_that_touches_a_finger_does_on_the_model(subject_and_frame):
    # A hand whose middle finger starts 15 mm off the model's, the thumb on its tip as
    # they are in the lab's recordings: joint by joint the tips would miss each other.
    subject, frame = subject_and_frame
    solver = _solver(subject, hands=True)
    q = solver.solve(frame)
    pinch = {"thumb_cmc_Z": 22, "thumb_cmc_X": -20, "thumb_mcp_Z": 7, "thumb_ip_Z": 13,
             "middle_mcp_Z": 31, "middle_pip_Z": 60, "middle_dip_Z": 18}
    fingers = np.radians([pinch.get(name.split("_", 1)[1], 0) for name in HAND_JOINTS])
    drawn = _hand_markers(solver, q, fingers)
    for side in "RL":
        across = drawn[f"{side}INDEX1"] - drawn[f"{side}PINKY1"]
        moved = 0.015 * across / np.linalg.norm(across)
        for k in range(1, 5):
            drawn[f"{side}MIDDLE{k}"] = drawn[f"{side}MIDDLE{k}"] + moved
            drawn[f"{side}THUMB{k}"] = drawn[f"{side}THUMB{k}"] + (k - 1) / 3 * moved
    for _ in range(FRAMES):
        q = solver.solve({**frame, **drawn})
    reached = _hand_markers(solver, q, solver.fingers)
    for side in "RL":
        apart = lambda hand: hand[f"{side}THUMB4"] - hand[f"{side}MIDDLE4"]
        assert np.linalg.norm(apart(reached) - apart(drawn)) < 0.003


def test_tips_seen_to_touch_meet_on_the_model(subject_and_frame, request):
    # The estimator leaves them 2.5 cm apart; the touch closes them in the moving
    # horizon, moves the other hand and the body no more than a little, and lets go.
    subject, frame = subject_and_frame
    if "mhe" not in request.node.callspec.id:
        pytest.skip("the sample-by-sample IK does not bring tips together")
    touched, alone = _solver(subject, hands=True), _solver(subject, hands=True)
    q = touched.solve(frame), alone.solve(frame)
    pinch = {"thumb_cmc_Z": 22, "thumb_cmc_X": -20, "thumb_mcp_Z": 7, "thumb_ip_Z": 13,
             "index_mcp_Z": 31, "index_pip_Z": 45, "index_dip_Z": 18}
    fingers = np.radians([pinch.get(name.split("_", 1)[1], 0) for name in HAND_JOINTS])
    seen = {**frame, **_hand_markers(touched, q[0], fingers)}
    apart = lambda solver, q, side: np.linalg.norm(np.subtract(*(
        _hand_markers(solver, q, solver.fingers)[f"{side}{tip}4"] for tip in ("THUMB", "INDEX"))))
    for _ in range(FRAMES):
        q = touched.step(seen, 1, (Touch(0, 1.0), NO_TOUCH)), alone.step(seen)
    assert apart(touched, q[0], "R") == pytest.approx(ocp_model.TOUCH_GAP, abs=0.002)
    assert apart(alone, q[1], "R") > 0.015
    # From the knuckle: the last joint alone would bend 17 deg more.
    last = HAND_JOINTS.index("right_index_dip_Z")
    assert np.degrees(touched.fingers - alone.fingers)[last] < 12.0
    assert apart(touched, q[0], "L") == pytest.approx(apart(alone, q[1], "L"), abs=0.001)
    assert np.degrees(np.abs(q[0][7:] - q[1][7:])).max() < 2.0
    for _ in range(FRAMES):
        q = touched.step(seen, 1, (NO_TOUCH, NO_TOUCH)), alone.step(seen)
    assert np.degrees(np.abs(touched.fingers - alone.fingers)).max() < request.node.tolerance


def test_the_fit_is_not_judged_on_the_bodys_landmarks_of_the_hands(subject_and_frame):
    # They weigh little once the hands are fitted: far from the model, they say nothing of it.
    subject, frame = subject_and_frame
    far = {name: np.add(at, 0.2) if name[1:] in ("THU", "MID", "PIN") else at for name, at in frame.items()}
    hands, alone = _solver(subject, hands=True), _solver(subject, hands=False)
    q = hands.solve(frame), alone.solve(frame)
    assert hands.fit_residual(q[0], far) == pytest.approx(hands.fit_residual(q[0], frame))
    assert alone.fit_residual(q[1], far) > alone.fit_residual(q[1], frame) + 0.05


def test_the_body_is_moved_onto_a_hand_as_the_model_has_it(subject_and_frame):
    # BodyPlacement puts the wrist landmarks where the model has them on its hand:
    # elsewhere, the model's hands were 2 to 3 cm behind the person's.
    subject, frame = subject_and_frame
    solver = _solver(subject, hands=True)
    q = solver.solve(frame)
    full = pin.neutral(solver.hand_model)
    full[joint_indices(solver.hand_model, list(solver.model.names)[1:])[0]] = q
    data = solver.hand_model.createData()
    pin.framesForwardKinematics(solver.hand_model, data, full)
    at = lambda name: data.oMf[solver.hand_model.getFrameId(name)].translation
    palm = _palm_frame(*(at(f"R{name}") - at("RHAND_WRIST") for name in ("INDEX1", "MIDDLE1", "PINKY1")))
    middle = palm.T @ ((at("RWRI") + at("RMWRI")) / 2 - at("RHAND_WRIST"))
    np.testing.assert_allclose(middle, WRIST_LANDMARKS, atol=0.004)


def test_a_hand_seen_again_is_weighed_in_and_one_seen_throughout_is_not(subject_and_frame, request, monkeypatch):
    # Against the same solver weighing a hand fully as soon as it is seen
    # (HAND_RAMP_SECONDS 0): a hand seen from the calibration on is fitted alike;
    # once gone for good, it moves less towards its new fingers in the first
    # frame back, and gets there all the same. Every IK moves the fingers some
    # way only in a frame (the sample-by-sample one at most about 0.1 rad), so
    # the first frame back moves less, not 1/16 as much.
    subject, frame = subject_and_frame
    placed = _solver(subject, hands=True)
    q = placed.solve(frame)
    first, then = _fingers(placed, 1), _fingers(placed, 2)
    before, after = {**frame, **_hand_markers(placed, q, first)}, {**frame, **_hand_markers(placed, q, then)}
    eased, at_once = _solver(subject, hands=True), _solver(subject, hands=True)
    eased.solve(before)
    with monkeypatch.context() as patched:
        patched.setattr(hand_fit, "HAND_RAMP_SECONDS", 0.0)
        at_once.solve(before)
    for _ in range(FRAMES):
        eased.solve(before), at_once.solve(before)
    assert np.array_equal(eased.fingers, at_once.fingers)
    for _ in range(LOST + 1):
        eased.solve(frame), at_once.solve(frame)
    starts = [solver.fingers.copy() for solver in (eased, at_once)]
    eased.solve(after), at_once.solve(after)
    moved = [np.abs(solver.fingers - start).max() for solver, start in zip((eased, at_once), starts)]
    assert moved[0] < 0.8 * moved[1]
    for _ in range(FRAMES):
        eased.solve(after)
    assert np.degrees(np.abs(eased.fingers - then)).max() < request.node.tolerance


def test_the_forearm_rolls_with_a_hand_seen_not_with_the_wrist_landmarks(subject_and_frame):
    # The wrist has no axial rotation, so the forearm rolls with the hand. The
    # body's two wrist landmarks, which say otherwise, only place the wrist while
    # the hand is seen; once it is not, the forearm rolls back to them.
    subject, frame = subject_and_frame
    solver = _solver(subject, hands=True)
    q = solver.solve(frame)
    pronation = {side: solver.model.joints[solver.model.getJointId(f"{side}_elbow_Y")].idx_q
                 for side in ("right", "left")}
    rolled = q.copy()
    for iq in pronation.values():
        middle = (solver.model.lowerPositionLimit[iq] + solver.model.upperPositionLimit[iq]) / 2
        rolled[iq] += np.copysign(np.radians(45), middle - q[iq])
    data = solver.model.createData()
    pin.framesForwardKinematics(solver.model, data, rolled)
    at = lambda name: data.oMf[solver.model.getFrameId(name)].translation.copy()
    turned = {**frame, **_hand_markers(solver, rolled, _fingers(solver, 4)),
              **{name: at(name) for name in ("RTHU", "RMID", "RPIN", "LTHU", "LMID", "LPIN")}}
    for pair in (("RWRI", "RMWRI"), ("LWRI", "LMWRI")):     # around the same middle, not rolled
        move = np.mean([at(name) - frame[name] for name in pair], axis=0)
        turned.update({name: frame[name] + move for name in pair})
    off = lambda posture, target: np.degrees(max(abs(posture[iq] - target[iq]) for iq in pronation.values()))
    for _ in range(FRAMES):
        followed = solver.solve(turned)
    assert off(followed, rolled) < 1.0
    for _ in range(FRAMES):
        back = solver.solve(frame)
    assert off(back, q) < 2.0


def test_the_wrist_bends_with_a_hand_seen_against_the_bodys_hand_landmarks(subject_and_frame):
    # The hand's own joints say it is bent 30 deg from where the body's thumb,
    # middle and little finger landmarks have it. Weighing fully, these held the
    # palm and the fingers bent back instead; weighed down, the wrist goes part
    # of the way (21-23 deg). Once the hand is not seen, it goes back to them.
    subject, frame = subject_and_frame
    solver = _solver(subject, hands=True)
    for _ in range(FRAMES):
        q = solver.solve(frame)
    wrists = [solver.model.joints[solver.model.getJointId(f"{side}_wrist_Z")].idx_q
              for side in ("right", "left")]
    bent = q.copy()
    bent[wrists] -= np.radians(30)
    seen = {**frame, **_hand_markers(solver, bent, _fingers(solver, 5))}
    for _ in range(FRAMES):
        followed = solver.solve(seen)
    assert np.degrees(q[wrists] - followed[wrists]).min() > 17
    for _ in range(FRAMES):
        back = solver.solve(frame)
    assert np.degrees(np.abs(back[wrists] - q[wrists])).max() < 2.0


def _bent_hands(solver, frame):
    """Settle ``solver`` on hands bent 30 deg from where the body's hand landmarks
    of ``frame`` have them. Returns the wrists' angles before and then, their
    indices, and the frame with the hands."""
    for _ in range(FRAMES):
        q = solver.solve(frame)
    wrists = [solver.model.joints[solver.model.getJointId(f"{side}_wrist_Z")].idx_q
              for side in ("right", "left")]
    bent = q.copy()
    bent[wrists] -= np.radians(30)
    seen = {**frame, **_hand_markers(solver, bent, _fingers(solver, 5))}
    for _ in range(FRAMES):
        followed = solver.solve(seen)
    return q[wrists], followed[wrists], wrists, seen


def test_a_hand_lost_for_three_frames_does_not_jerk(subject_and_frame):
    # On a lab recording, a hand in plain view was lost for 1 to 4 frames 59
    # times in 80 s: the body's landmarks, weighing fully at once, turned the
    # palm by 25 deg (median), and it came back.
    subject, frame = subject_and_frame
    solver = _solver(subject, hands=True)
    _, followed, wrists, seen = _bent_hands(solver, frame)
    angles = [solver.solve(f)[wrists] for f in [frame] * 3 + [seen] * 5]
    # 21 deg when it was dropped at once.
    assert np.degrees(np.abs(np.array(angles) - followed)).max() < 8.0


def test_a_hand_lost_for_good_is_let_go_step_by_step(subject_and_frame):
    subject, frame = subject_and_frame
    solver = _solver(subject, hands=True)
    flat, followed, wrists, _ = _bent_hands(solver, frame)
    angles = np.degrees([followed] + [solver.solve(frame)[wrists] for _ in range(2 * LOST)])
    assert np.abs(np.diff(angles, axis=0)).max() < 6.0
    assert np.abs(angles[-1] - np.degrees(flat)).max() < 3.0


def test_a_hand_is_let_go_in_the_same_time_when_the_run_skips_frames(subject_and_frame):
    # One camera frame in four processed: a quarter of the steps, for the same 0.4 s.
    subject, frame = subject_and_frame
    solver = _solver(subject, hands=True)
    flat, _, wrists, _ = _bent_hands(solver, frame)
    for _ in range(LOST // 4 + solver.settings.N + 3):
        q = solver.step(frame, advance=4)
    assert np.degrees(np.abs(q[wrists] - flat)).max() < 3.0


def test_a_hand_seen_before_a_gap_does_not_come_back_after_it(subject_and_frame):
    subject, frame = subject_and_frame
    solver = _solver(subject, hands=True)
    flat, _, wrists, _ = _bent_hands(solver, frame)
    angles = [solver.start_trial(frame)[wrists]] + [solver.solve(frame)[wrists] for _ in range(5)]
    assert np.degrees(np.abs(np.array(angles) - flat)).max() < 3.0


def test_a_hand_never_seen_changes_nothing(subject_and_frame):
    subject, frame = subject_and_frame
    alone, solver = _solver(subject, hands=False), _solver(subject, hands=True)
    for _ in range(5):
        q, q_alone = solver.solve(frame), alone.solve(frame)
    assert np.degrees(np.abs(q[7:] - q_alone[7:])).max() < 0.5
