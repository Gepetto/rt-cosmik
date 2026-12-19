#!/usr/bin/env python3
"""Do the hands' joints help the body's IK? Replay a run's IK with and without them.

A run with hands on records, in markers.csv, the filtered landmarks the IK
fitted and each hand's 21 joints, which nothing fits. This replays the IK on
them, offline, as the run did (calibration on its first tracked frame, no IK on
a LOST one, the restart after a gap, the shoulder re-seed), in these variants:

- ``today``: the body model's IK. Its joint angles must be the run's: the check
  that the replay is the run.
- ``hands_*``, the full model: the body model with both hands' finger chains
  (:func:`~rtcosmik.human_model.hand_chain.add_hand_chains`), sized from the
  run's hands (:func:`~rtcosmik.human_model.hand_chain.hand_lengths_from_markers`,
  both sides' averaged), fitting the hands' 42 joints in the body's MHE.
- ``palm_*``, palm markers and a finger fit: each hand's wrist, index, middle
  and little MCP joints as markers on the body's hand segment, where the chain
  has them, fitted in the body's MHE; then each seen hand's finger joints, the
  body's fixed, by Gauss-Newton steps of a QP held within the joints' limits.

A hand's markers weigh ``w`` (``_w<w>``) at a horizon node whose hand was seen
(all 21 joints), 0 at one whose hand was not. ``_nlf_off``: the body landmarks
on the hand segment weigh 0 at a node whose hand was seen. ``_placed``: the
hand hangs from the model's wrist by how far, along the hand's long axis, the
run's hand's wrist joint sits from the model's wrist under today's postures
(the median, both sides' averaged), instead of at the model's wrist joint. The
other two components are left out: they turn with today's pronation, which is
what the hands are to correct.

Each variant is written as a run directory that compare_to_mocap.py scores
(joint_angles.csv with the run's columns, the fingers' angles in
finger_angles.csv, the run's run_info.json), and a summary is printed and
written to summary.json: the IK's time per frame from ``SETTLED_S`` after the
calibration on, the code generation's, the hands' joint residuals, the distance
from the hand's wrist joint to the model's wrist, and the angles' jump when a
hand comes back.

    python3 scripts/python/eval/hand_ik_experiment.py output/hands-ik/comfi/* \\
        --out output/hands-ik/replay

The settings must be the run's (checked against its run_info.json). Each hand
model's solver is generated once, under the OCP artefact root, and reused for
every subject.
"""
import argparse
import json
import shutil
import time
from collections import deque
from pathlib import Path

import numpy as np
import pandas as pd
import pinocchio as pin

from rtcosmik.config_loader import settings
from rtcosmik.hands.stream import HAND_MARKERS
from rtcosmik.human_model.hand_chain import HAND_JOINTS, add_hand_chains, hand_lengths_from_markers
from rtcosmik.ik import ocp_model
from rtcosmik.ik.ik import RT_SWIKA_ACADOS, quadprog_solve_qp
from rtcosmik.pipeline.solver import HumanSolver

#: (name, model: None, "hands" or "palm", weight of a seen hand's markers,
#: whether the body's landmarks on a seen hand weigh 0, whether the hand is placed)
VARIANTS = (("today", None, None, False, False),
            ("hands_w1", "hands", 1.0, False, False),
            ("hands_w0.2", "hands", 0.2, False, False),
            ("hands_w1_nlf_off", "hands", 1.0, True, False),
            ("hands_w1_placed", "hands", 1.0, False, True),
            ("hands_w1_placed_nlf_off", "hands", 1.0, True, True),
            ("palm_w1_placed", "palm", 1.0, False, True),
            ("palm_w1_placed_nlf_off", "palm", 1.0, True, True))
SIDES = {"R": "Right", "L": "Left"}
#: The hand's joints the palm variants fit with the body, after the side.
PALM = ("HAND_WRIST", "INDEX1", "MIDDLE1", "PINKY1")
#: Gauss-Newton steps of the palm variants' finger fit, each frame.
FINGER_STEPS = 2
#: Seconds after the calibration from which the IK's time counts.
SETTLED_S = 5.0
#: Frames a hand must have been unseen for its next sighting to be a return.
RETURN_AFTER = 5
#: The angles whose jump at a hand's return is reported, after the side.
WATCHED = ("Elbow_Pronation", "Wrist_Flexion", "Wrist_Radial")


def side_markers(side):
    """A side's 21 hand joint names, in the estimator's order."""
    return [name for name in HAND_MARKERS if name[0] == side]


def seen(frame, side):
    """Whether all of a side's 21 hand joints were measured in ``frame``."""
    return all(np.isfinite(frame[name]).all() for name in side_markers(side))


def body(frame):
    return {name: frame[name] for name in settings.marker_names}


def filled(frame):
    """``frame`` with an unmeasured hand joint at 0: it weighs 0, but must be a number."""
    return {name: np.nan_to_num(value) for name, value in frame.items()}


def set_node_weights(solver, weights, cost_weights):
    """Weigh each marker at each node of an acados MHE: ``weights`` (N, markers).

    The solver keeps one marker weight vector for every node; this sets one per
    node, and marks the cost weights applied so that its ``solve`` keeps them.
    """
    w_markers, w_state, w_control = cost_weights
    for k, node in enumerate(weights):
        solver._ocp_solver.cost_set(k, "W", solver._build_block_weight(
            w_markers, w_state, w_control, solver._nmc, solver._nx, solver._nu,
            terminal=k == solver._Nh, marker_weights=node))
    solver._w_cache = np.asarray(cost_weights, dtype=float)


def hand_model(body_model, lengths, root):
    """The body model with both hands' chains, hung from each wrist at ``root``
    (the hand segment's frame; its third component 0, so the same on both sides)."""
    model = add_hand_chains(body_model, {digit: (np.asarray(base) + root, bones)
                                         for digit, (base, bones) in lengths.items()})
    for side in SIDES:
        fid = model.getFrameId(f"{side}HAND_WRIST")
        frame = model.frames[fid]
        frame.placement = pin.SE3(np.eye(3), np.asarray(root, dtype=float))
        model.frames[fid] = frame              # get-modify-set; in-place does not stick
    return model


def palm_model(body_model, full_model):
    """The body model with each hand's ``PALM`` joints as markers on its hand
    segment, where ``full_model`` (:func:`hand_model`) has them."""
    model = pin.Model(body_model)
    data = full_model.createData()
    pin.framesForwardKinematics(full_model, data, pin.neutral(full_model))
    for side, word in SIDES.items():
        joint = model.getJointId(f"{word.lower()}_wrist_X")
        for name in PALM:
            placement = data.oMi[joint].actInv(data.oMf[full_model.getFrameId(f"{side}{name}")])
            model.addFrame(pin.Frame(f"{side}{name}", joint, model.getFrameId(model.names[joint]),
                                     placement, pin.FrameType.OP_FRAME), False)
    return model


def fit_fingers(model, data, q, frame, side, mu):
    """``q`` with one hand's finger joints fitted to its joints in ``frame``, the
    rest of ``q`` fixed: ``FINGER_STEPS`` Gauss-Newton steps, each a QP held
    within the joints' limits and pulled by ``mu`` towards the posture it started from."""
    joints = [model.getJointId(name) for name in HAND_JOINTS
              if name.startswith(SIDES[side].lower())]
    iq = [model.joints[j].idx_q for j in joints]
    iv = [model.joints[j].idx_v for j in joints]
    names = side_markers(side)[1:]             # the wrist does not move with the fingers
    frames = [model.getFrameId(name) for name in names]
    target = np.concatenate([frame[name] for name in names])
    lower, upper = model.lowerPositionLimit[iq], model.upperPositionLimit[iq]
    q = np.array(q, dtype=float)
    start, eye = q[iq].copy(), np.eye(len(iq))
    for _ in range(FINGER_STEPS):
        pin.computeJointJacobians(model, data, q)
        pin.updateFramePlacements(model, data)
        jacobian = np.vstack([pin.getFrameJacobian(model, data, f, pin.LOCAL_WORLD_ALIGNED)[:3, iv]
                              for f in frames])
        residual = np.concatenate([data.oMf[f].translation for f in frames]) - target
        x = q[iq]
        q[iq] = x + quadprog_solve_qp(jacobian.T @ jacobian + mu * eye,
                                      jacobian.T @ residual + mu * (x - start),
                                      np.vstack([eye, -eye]), np.concatenate([upper - x, x - lower]))
    return q


class _HandsSolver(HumanSolver):
    """The body calibrated as today, then the hands' markers fitted too (see the
    module's docstring). A restart settles the body as today and keeps the
    fingers' last posture. ``full_model`` is the model of the ``q`` it returns,
    the body's joints then the hands'."""

    #: The hands' markers in the MHE, and where its generated solver goes.
    hand_names, artefacts = (), None

    def __init__(self, lengths, root, hand_weight, nlf_off, export_root, **subject):
        super().__init__(settings, **subject)
        self.lengths, self.root, self.hand_weight, self.nlf_off = lengths, root, hand_weight, nlf_off
        self.export_root = export_root
        self.body_model = self.full_model = None
        self.codegen_s = None
        self._seen = self._weights = self._on_hand = None

    def calibrate(self, frame):
        super().calibrate(body(frame))
        self.body_model = self.model
        self._on_hand = {side: {name for name in settings.marker_names
                                if self._parent(name) == f"{word.lower()}_wrist_X"}
                         for side, word in SIDES.items()}
        self.full_model = hand_model(self.body_model, self.lengths, self.root)
        self._build()
        self.data, self._fit_data = self.model.createData(), self.model.createData()
        return self._restart(frame, np.zeros(len(HAND_JOINTS)))

    def start_trial(self, frame):
        fingers = self._fingers()
        model, self.model = self.model, self.body_model
        try:
            super().start_trial(body(frame))
        finally:
            self.model = model
        return self._restart(frame, fingers)

    def _solve_mhe(self, frame, append=True):
        if self.body_model is None:               # the body's calibration
            return super()._solve_mhe(frame, append)
        if append:
            self._window.append(filled(frame))
            self._seen.append({side: seen(frame, side) for side in SIDES})
        weights = np.array([self._marker_weights(node) for node in self._seen])
        if self._weights is None or not np.array_equal(weights, self._weights):
            set_node_weights(self._ik, weights, settings.cost_weights)
            self._weights = weights
        return self._posture(super()._solve_mhe(frame, append=False), frame)

    def _parent(self, marker):
        model = self.body_model
        return model.names[model.frames[model.getFrameId(marker)].parentJoint]

    def _marker_weights(self, node_seen):
        weights = []
        for name in self._ik.markers:
            side = name[0]
            if name in self.hand_names:
                weights.append(self.hand_weight if node_seen[side] else 0.0)
            elif self.nlf_off and node_seen.get(side) and name in self._on_hand[side]:
                weights.append(0.0)
            else:
                weights.append(1.0 if name in settings.keys_to_track_list else 0.0)
        return weights

    def _refill(self, frame):
        """The horizon's measurements all ``frame``, after a calibration or a restart."""
        self._reseed = self._branch_reseed()
        self._window = deque([filled(frame)] * settings.N, maxlen=settings.N)
        self._seen = deque([{side: seen(frame, side) for side in SIDES}] * settings.N,
                           maxlen=settings.N)
        self._weights = None

    def _mhe(self, keys):
        directory = (Path(self.export_root) / self.artefacts / settings.mhe_backend
                     / settings.mhe_profile / f"N{settings.N}")
        directory.mkdir(parents=True, exist_ok=True)
        args = dict(export_dir=str(directory), acados_source_dir=settings.acados_source_dir,
                    solver_options=ocp_model.profile_options(settings.mhe_backend,
                                                             settings.mhe_profile))
        try:
            solver = RT_SWIKA_ACADOS(self.model, keys, settings.N, settings.dt, build=False, **args)
        except (RuntimeError, FileNotFoundError, OSError):
            start = time.perf_counter()
            solver = RT_SWIKA_ACADOS(self.model, keys, settings.N, settings.dt, **args)
            self.codegen_s = time.perf_counter() - start
        solver.set_model_params(self.model)
        return solver


class HandSolver(_HandsSolver):
    """The full model in the MHE (``hands_*``)."""

    hand_names, artefacts = frozenset(HAND_MARKERS), "hand-chains"

    def _build(self):
        self.model = self.full_model
        self._ik = self._mhe(list(settings.marker_names) + list(HAND_MARKERS))

    def _restart(self, frame, fingers):
        """The body's horizon, with the fingers at ``fingers`` and still."""
        body_nq, body_nv = self.body_model.nq, self.body_model.nv
        # The first-frame fit leaves CasADi matrices, which one index flattens.
        body_x, body_u = np.array(self._x, dtype=float), np.array(self._u, dtype=float)
        x = np.zeros((self.model.nq + self.model.nv, settings.N))
        x[:body_nq] = body_x[:body_nq]
        x[body_nq:self.model.nq] = fingers[:, None]
        x[self.model.nq:self.model.nq + body_nv] = body_x[body_nq:]
        u = np.zeros((self.model.nv, settings.N))
        u[:body_nv] = body_u
        self._x, self._u = x, u
        self._refill(frame)
        return self._x[:self.model.nq, -1].copy()

    def _posture(self, q, frame):
        return q

    def _fingers(self):
        return np.array(self._x, dtype=float)[self.body_model.nq:self.model.nq, -1].copy()


class PalmSolver(_HandsSolver):
    """Palm markers in the MHE, then a finger fit per seen hand (``palm_*``)."""

    hand_names, artefacts = frozenset(f"{s}{n}" for s in SIDES for n in PALM), "palm-markers"

    def _build(self):
        self.model = palm_model(self.body_model, self.full_model)
        self._ik = self._mhe(list(settings.marker_names)
                             + [f"{side}{name}" for side in SIDES for name in PALM])
        self._full_data = self.full_model.createData()
        self._finger_q = None

    def _restart(self, frame, fingers):
        self._x, self._u = np.array(self._x, dtype=float), np.array(self._u, dtype=float)
        self._finger_q = np.array(fingers, dtype=float)
        self._refill(frame)
        return np.concatenate([self._x[:self.model.nq, -1], self._finger_q])

    def _posture(self, q, frame):
        q = np.concatenate([q, self._finger_q])
        mu = settings.cost_weights[1] / (settings.cost_weights[0] * self.hand_weight)
        for side in SIDES:
            if seen(frame, side):
                q = fit_fingers(self.full_model, self._full_data, q, frame, side, mu)
        self._finger_q = q[self.body_model.nq:].copy()
        return q

    def _fingers(self):
        return self._finger_q.copy()

    def fit_residual(self, q, mks_dict):
        return super().fit_residual(np.asarray(q)[:self.model.nq], mks_dict)


def check_settings(info):
    ik = info["ik"]
    ours = {"type": settings.ik_type, "mhe_backend": settings.mhe_backend,
            "horizon_N": settings.N, "cost_weights": list(settings.cost_weights),
            "mhe_profile": settings.mhe_profile,
            "keys_to_track_list": list(settings.keys_to_track_list),
            "locked_joints": list(settings.locked_joints)}
    differ = [key for key in ours if ik.get(key) != ours[key]]
    if info["fps"] != settings.fs:
        differ.append("fs")
    if differ:
        raise SystemExit(f"the settings differ from the run's in {', '.join(differ)}")
    if settings.mhe_backend != "acados" or settings.ik_type != "mhe":
        raise SystemExit("the hand variants need the acados MHE")


def hand_lengths(frames):
    """Both sides' hand lengths from the frames that saw them, averaged."""
    sides = [hand_lengths_from_markers(
        np.array([[frame[name] for name in side_markers(side)] for frame in frames]),
        SIDES[side].lower()) for side in SIDES]
    return {digit: (np.mean([s[digit][0] for s in sides], axis=0),
                    tuple(np.mean([s[digit][1] for s in sides], axis=0))) for digit in sides[0]}


def hand_root(model, qs, frames):
    """Where the run's hands' wrist joint sits from the model's wrist along the
    hand's long axis, under postures ``qs``: the median, both sides' averaged,
    as a point of the hand segment's frame."""
    data = model.createData()
    along = []
    for side, word in SIDES.items():
        joint = model.getJointId(f"{word.lower()}_wrist_X")
        values = []
        for q, frame in zip(qs, frames):
            if q is None or not seen(frame, side):
                continue
            pin.forwardKinematics(model, data, q)
            wrist = data.oMi[joint]
            values.append((wrist.rotation.T @ (frame[f"{side}HAND_WRIST"] - wrist.translation))[1])
        along.append(np.median(values))
    return np.array([0.0, float(np.mean(along)), 0.0])


def replay(solver, frames, status):
    """Each row's ``q`` (None on a LOST row), and the IK's time on each stepped
    row from ``SETTLED_S`` after the calibration on (ms)."""
    qs, ms = [], []
    gap, last_restart, calibrated_at = 0, None, None
    interval = round(settings.restart_interval * settings.fs)
    for i, (frame, state) in enumerate(zip(frames, status)):
        if state == "lost":
            gap += 1
            qs.append(None)
            continue
        if solver.calibrated:
            start = time.perf_counter()
            q = solver.step(frame)
            if gap and settings.restart_residual is not None:
                if (solver.fit_residual(q, frame) > settings.restart_residual
                        and (last_restart is None or i - last_restart >= interval)):
                    q, last_restart = solver.start_trial(frame), i
            if i - calibrated_at >= SETTLED_S * settings.fs:
                ms.append((time.perf_counter() - start) * 1e3)
        else:
            q, calibrated_at = solver.calibrate(frame), i
        gap = 0
        qs.append(np.array(q, dtype=float))
    return qs, np.array(ms)


def measure(model, qs, frames):
    """Per side: the hand's wrist joint to the model's wrist (mm) and, with a
    hand model, the mean of its 21 joints' residuals (mm), on the rows it was seen."""
    data = model.createData()
    hands = model.existFrame("RHAND_WRIST")
    out = {side: {"wrist_mm": [], "joints_mm": []} for side in SIDES}
    for q, frame in zip(qs, frames):
        if q is None:
            continue
        pin.framesForwardKinematics(model, data, q)
        for side in SIDES:
            if not seen(frame, side):
                continue
            wrist = data.oMi[model.getJointId(f"{SIDES[side].lower()}_wrist_X")].translation
            out[side]["wrist_mm"].append(np.linalg.norm(wrist - frame[f"{side}HAND_WRIST"]) * 1e3)
            if hands:
                out[side]["joints_mm"].append(1e3 * np.mean([
                    np.linalg.norm(data.oMf[model.getFrameId(name)].translation - frame[name])
                    for name in side_markers(side)]))
    return out


def jumps(qs, frames):
    """Per side and watched angle: its change (deg) at each of the hand's returns,
    and its median change from row to row, for scale."""
    names = list(settings.joint_angles_names)
    rows = [i for i, q in enumerate(qs) if q is not None]
    out = {}
    for side, word in SIDES.items():
        unseen, returns = 0, []
        for previous, i in zip(rows, rows[1:]):
            if seen(frames[i], side) and unseen >= RETURN_AFTER:
                returns.append((previous, i))
            unseen = 0 if seen(frames[i], side) else unseen + (i - previous)
        for angle in WATCHED:
            column = next(k for k, n in enumerate(names) if n.startswith(f"{word}_{angle}"))
            steps = np.degrees(np.abs([qs[i][column] - qs[p][column] for p, i in zip(rows, rows[1:])]))
            at = np.degrees(np.abs([qs[i][column] - qs[p][column] for p, i in returns]))
            out[f"{word}_{angle}"] = {"returns": len(returns), "median_step_deg": float(np.median(steps)),
                                      "return_deg": [float(v) for v in at]}
    return out


def write(out_dir, run_dir, qs, nq_body):
    out_dir.mkdir(parents=True, exist_ok=True)
    angles = pd.read_csv(run_dir / "joint_angles.csv", low_memory=False)
    names = list(settings.joint_angles_names)
    body_q = np.array([q[:nq_body] if q is not None else np.full(nq_body, np.nan) for q in qs])
    angles[names] = body_q
    angles.to_csv(out_dir / "joint_angles.csv", index=False)
    if any(q is not None and len(q) > nq_body for q in qs):
        fingers = np.array([q[nq_body:] if q is not None else np.full(len(HAND_JOINTS), np.nan)
                            for q in qs])
        pd.DataFrame(fingers, columns=list(HAND_JOINTS)).to_csv(out_dir / "finger_angles.csv",
                                                                index=False)
    shutil.copy(run_dir / "run_info.json", out_dir / "run_info.json")


def summarise(values, tail=False):
    values = np.asarray(values, dtype=float)
    if not len(values):
        return None
    out = {"median": float(np.median(values)), "p90": float(np.percentile(values, 90))}
    if tail:
        out.update(p99=float(np.percentile(values, 99)), max=float(values.max()))
    return out


def run(run_dir, out_root, export_root):
    info = json.load(open(run_dir / "run_info.json"))
    check_settings(info)
    table = pd.read_csv(run_dir / "markers.csv", low_memory=False)
    names = list(settings.marker_names) + list(HAND_MARKERS)
    xyz = np.stack([table[[f"{n}_{a}" for a in "xyz"]].to_numpy(float) for n in names], axis=1)
    frames = [dict(zip(names, row)) for row in xyz]
    status = list(table["status"])
    subject = info["subject"]
    lengths = hand_lengths(frames)
    nq_body = len(settings.joint_angles_names)
    reference = pd.read_csv(run_dir / "joint_angles.csv", low_memory=False)[
        list(settings.joint_angles_names)].to_numpy(float)
    summary, root = {}, None
    for name, kind, weight, nlf_off, placed in VARIANTS:
        if kind is None:
            solver = HumanSolver(settings, **subject)
        else:
            solver = (HandSolver if kind == "hands" else PalmSolver)(
                lengths, root if placed else np.zeros(3), weight, nlf_off, export_root, **subject)
        qs, ms = replay(solver, frames, status)
        if kind is None:
            root = hand_root(solver.model, qs, frames)
            summary["hand_root_mm"] = (root * 1e3).tolist()
        write(out_root / run_dir.name / name, run_dir, qs, nq_body)
        tracked = [i for i, q in enumerate(qs) if q is not None]
        # The joint angles, past the free flyer's translation and quaternion.
        change = np.abs(np.array([qs[i][7:nq_body] for i in tracked]) - reference[tracked, 7:])
        model = solver.model if kind is None else solver.full_model
        summary[name] = {
            "ik_ms": summarise(ms, tail=True),
            "codegen_s": getattr(solver, "codegen_s", None),
            "max_change_from_run_deg": float(np.degrees(np.nanmax(change))),
            "hands": {side: {key: summarise(v) for key, v in values.items()}
                      for side, values in measure(model, qs, frames).items()},
            "returns": jumps(qs, frames),
        }
        print_variant(run_dir.name, name, summary[name])
    print(f"{run_dir.name:22} hand root {summary['hand_root_mm'][1]:+.0f} mm along the hand's axis",
          flush=True)
    with open(out_root / run_dir.name / "summary.json", "w") as handle:
        json.dump(summary, handle, indent=2)


def print_variant(run_name, name, s):
    def cell(stat):
        return "-" if stat is None else f"{stat['median']:.1f}/{stat['p90']:.1f}"
    ik = s["ik_ms"]
    hands = "  ".join(f"{side} wrist {cell(v['wrist_mm'])} joints {cell(v['joints_mm'])}"
                      for side, v in s["hands"].items())
    codegen = f"  codegen {s['codegen_s']:.0f} s" if s["codegen_s"] else ""
    print(f"{run_name:22} {name:24} IK ms {ik['median']:.2f}/{ik['p90']:.2f}/{ik['p99']:.2f}"
          f"/{ik['max']:.1f}  change from run {s['max_change_from_run_deg']:.2f} deg  "
          f"[mm, median/p90] {hands}{codegen}", flush=True)
    for angle, r in s["returns"].items():
        if r["returns"]:
            print(f"{'':48}{angle:22} {r['returns']} returns: jump median "
                  f"{np.median(r['return_deg']):.1f}, max {max(r['return_deg']):.1f} deg "
                  f"(row to row {r['median_step_deg']:.2f})")


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("runs", nargs="+", type=Path, metavar="RUN_DIR")
    parser.add_argument("--out", type=Path, required=True, metavar="DIR")
    args = parser.parse_args()
    export_root = Path(ocp_model.artifact_root(settings))
    for run_dir in args.runs:
        run(run_dir, args.out, export_root)


if __name__ == "__main__":
    main()
