#!/usr/bin/env python3
"""The paper's posture-only REBA of each run against the reference, over every trial found.

Needs the runs (``scripts/table1.py``) and the reference (``scripts/reference.py``).
For each run, under ``<out>/reba/<run>/``:

  trials.csv          agreement per trial, pairing and angle reference
  participants.csv    the same with each participant's frames pooled
  summary.csv         participant mean, SD and n of every figure, and all frames pooled
  confusion.csv       risk-level counts and shares per reference level
  representative.csv  postures picked on the estimate (causal pairing), reference beside
  frames/             per-frame REBA of estimate and reference (causal)
  summary.md          the tables above, condensed; failed trials and trials without a held peak

    python3 paper/scripts/reba.py [--out output/paper] [--runs nlf_0-2-4-6 mmpose_0-2-4-6 ...]

``tables.py`` then writes Tables S5 (REBA columns), S6 and S7 from them. The REBA is
the paper's (rtcosmik_paper.reba_posture), not the toolbox's live one.
"""
import argparse
import csv
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from rtcosmik_paper import REPO  # noqa: E402
from rtcosmik_paper.jobs import use_settings  # noqa: E402
from rtcosmik_paper.settings import COMFI  # noqa: E402

import numpy as np  # noqa: E402

#: The runs the paper analyses; a peak posture is one the estimate holds 0.5 s (20 frames).
RUNS = ["nlf_0-2-4-6", "nlf_0-2", "nlf_0-4", "nlf_0", "nlf2d_0-2-4-6", "mmpose_0-2-4-6"]
HOLD_FRAMES = 20
KEYS = ["arm", "pairing", "angles"]


def trials_of(runs, arm):
    return sorted((d.parts[-3], d.parts[-2], d) for d in Path(runs).glob(f"*/*/{arm}")
                  if (d / "joint_angles.csv").exists())


def out_of_fold(run_dir):
    """Whether the run's landmarks come from a fold's landmark map (fitted without its participant);
    None for a run without one (the baseline)."""
    path = run_dir / "run_info.json"
    landmarks = json.loads(path.read_text()).get("trial", {}).get("landmarks", "") if path.exists() else ""
    return True if "landmark map of fold" in landmarks else None


def write(path, fields, rows):
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def peak_summary(ra, rows):
    """How the reference rates the estimate's held peaks: participant mean, SD, n."""
    by = {}
    for r in rows:
        if r["selection"] == "peak" and np.isfinite(r["ref_reba"]):
            by.setdefault(r["participant"], []).append(r)
    stat = lambda f: ra.mean_sd([np.mean([f(r) for r in v]) for v in by.values()])
    return {"trials": sum(len(v) for v in by.values()),
            "est_reba": stat(lambda r: r["held_reba"]), "ref_reba": stat(lambda r: r["ref_reba"]),
            "error": stat(lambda r: r["held_reba"] - r["ref_reba"]),
            "same_level_pct": stat(lambda r: 100.0 * (r["est_risk"] == r["ref_risk"])),
            "ref_higher_pct": stat(lambda r: 100.0 * (r["ref_risk"] > r["est_risk"])),
            "ref_lower_pct": stat(lambda r: 100.0 * (r["ref_risk"] < r["est_risk"]))}


def analyse(ra, reference, arm, trials, out):
    from rtcosmik_paper import comfi
    from rtcosmik_paper.reba_posture import RISK_NAMES
    (out / "frames").mkdir(parents=True, exist_ok=True)
    hold = HOLD_FRAMES
    combos = [(p, a) for p in ra.PAIRINGS for a in ra.ANGLE_REFERENCES]
    series = {c: [] for c in combos}
    trial_rows, postures, lags, provenance, failed, unheld = [], [], [], set(), [], []
    for participant, task, run_dir in trials:
        try:
            pairs, lag = ra.paired_scores(run_dir, reference / participant / task,
                                          comfi.clock_offset(participant, task))
        except Exception as exc:
            failed.append(f"{participant}/{task}: {type(exc).__name__}: {exc}")
            continue
        provenance.add(out_of_fold(run_dir))
        lags.append(lag)
        frames = {}
        for (pairing, angles), pair in pairs.items():
            est, ref = pair["est"]["reba"], pair["ref"]["reba"]
            series[pairing, angles].append((participant, task, est, ref))
            trial_rows.append({"arm": arm, "participant": participant, "task": task, "lag": lag,
                               "pairing": pairing, "angles": angles, **ra.agreement(est, ref)})
            if pairing == "causal":
                frames.update({"frame": pair["frame"], f"{angles}_est": est, f"{angles}_ref": ref})
                rows = ra.representative_postures(pair, hold)
                if not any(row["selection"] == "peak" for row in rows):
                    unheld.append(f"{participant}/{task} ({angles})")
                postures += [{"arm": arm, "participant": participant, "task": task,
                              "angles": angles, **row} for row in rows]
        np.savez_compressed(out / "frames" / f"{participant}_{task}.npz", **frames)
    if not lags:
        return 0, failed

    participant_rows, summary_rows, confusion_rows, tables = [], [], [], {}
    for (pairing, angles), items in series.items():
        key = {"arm": arm, "pairing": pairing, "angles": angles}
        for task in ["all"] + sorted({t for _, t, _, _ in items}):
            chosen = [(p, e, r) for p, t, e, r in items if task in ("all", t)]
            participants, across, pooled = ra.summarize(chosen)
            participant_rows += [{**key, "task": task, "participant": p, **a}
                                 for p, a in participants.items()]
            row = {**key, "task": task, "participants": len(participants)}
            for metric, (mean, sd, n) in across.items():
                row.update({f"{metric}_mean": mean, f"{metric}_sd": sd, f"{metric}_n": n,
                            f"{metric}_pooled": pooled[metric]})
            summary_rows.append(row)
            if task == "all":
                tables[pairing, angles] = (across, pooled)
                shares = ra.by_reference_level(pooled["confusion"])
                confusion_rows += [{**key, "reference": RISK_NAMES[i], "estimate": RISK_NAMES[j],
                                    "frames": int(pooled["confusion"][i, j]),
                                    "share_of_reference_pct": 100 * shares[i, j]}
                                   for i in range(ra.LEVELS) for j in range(ra.LEVELS)]

    write(out / "trials.csv", KEYS + ["participant", "task", "lag", *ra.SCALARS], trial_rows)
    write(out / "participants.csv", KEYS + ["task", "participant", *ra.SCALARS], participant_rows)
    write(out / "summary.csv", list(summary_rows[0]), summary_rows)
    write(out / "confusion.csv", KEYS + ["reference", "estimate", "frames",
                                         "share_of_reference_pct"], confusion_rows)
    write(out / "representative.csv", list(postures[0]), postures)
    peaks = {a: peak_summary(ra, [r for r in postures if r["angles"] == a])
             for a in ra.ANGLE_REFERENCES}
    report(out / "summary.md", arm, ra, RISK_NAMES, tables, peaks, hold, len(lags), lags,
           provenance, failed, unheld)
    return len(lags), failed


def report(path, arm, ra, levels, tables, peaks, hold, trials, lags, provenance, failed,
           unheld):
    pm = lambda t, d=2: f"{t[0]:.{d}f} ± {t[1]:.{d}f}"
    final = provenance == {True}
    lines = [f"# Posture-only REBA: {arm}", "",
             f"{trials} trials; lag beyond the clock offset {np.mean(lags):.1f} ± "
             f"{np.std(lags):.1f} frames. Landmark maps: "
             + ("out-of-fold." if final else "NOT all recorded as out-of-fold: not final."),
             "Figures are participant mean ± SD, each participant's frames pooled.", ""]
    if failed:
        lines += ["Failed trials (not in any figure):", *[f"- {f}" for f in failed], ""]
    lines += ["## Agreement", "",
              "Frames: those both estimate and reference score, all trials pooled.", "",
              "| pairing | angles | frames | REBA est | REBA ref | bias | MAE | exact % "
              "| risk agree % | weighted kappa |", "|---|---|---|---|---|---|---|---|---|---|"]
    for (pairing, angles), (a, pooled) in tables.items():
        lines.append(f"| {pairing} | {angles} | {pooled['frames']} | {pm(a['reba_est_mean'])} | "
                     f"{pm(a['reba_ref_mean'])} | {pm(a['reba_bias'])} | {pm(a['reba_mae'])} | "
                     f"{pm(a['reba_exact_pct'], 1)} | {pm(a['risk_agree_pct'], 1)} | "
                     f"{pm(a['risk_kappa'])} |")
    lines += ["", "## Frames the reference rates high or very high", "",
              "| pairing | angles | participants | frames | rated lower % | rated below high % "
              "| signed error | pooled rated lower % |", "|---|---|---|---|---|---|---|---|"]
    for (pairing, angles), (a, pooled) in tables.items():
        lines.append(f"| {pairing} | {angles} | {a['high_under_pct'][2]} | "
                     f"{pooled['high_frames']} | {pm(a['high_under_pct'], 1)} | "
                     f"{pm(a['high_missed_pct'], 1)} | {pm(a['high_bias'])} | "
                     f"{pooled['high_under_pct']:.1f} |")
    for (pairing, angles), (_, pooled) in tables.items():
        if pairing != "causal":
            continue
        shares = ra.by_reference_level(pooled["confusion"])
        lines += ["", f"## Confusion, causal, {angles}", "",
                  "Rows: reference level. Columns: estimate level. Frames (share of the row).", "",
                  "| reference | " + " | ".join(levels) + " |", "|---|" + "---|" * len(levels)]
        for i, name in enumerate(levels):
            cells = [f"{pooled['confusion'][i, j]} ({100 * shares[i, j]:.1f}%)"
                     if pooled["confusion"][i].sum() else "0" for j in range(len(levels))]
            lines.append(f"| {name} | " + " | ".join(cells) + " |")
    lines += ["", "## Peak postures picked on the estimate", "",
              f"One per trial: the highest REBA the estimate stays at or above for {hold} "
              f"frames, at the frame with that score nearest the middle of the longest such "
              f"spell; causal pairing.", "",
              "| angles | trials | REBA held | REBA ref | held - ref | same level % "
              "| reference higher % | reference lower % |", "|---|---|---|---|---|---|---|---|"]
    for angles, p in peaks.items():
        lines.append(f"| {angles} | {p['trials']} | {pm(p['est_reba'])} | {pm(p['ref_reba'])} | "
                     f"{pm(p['error'])} | {pm(p['same_level_pct'], 1)} | "
                     f"{pm(p['ref_higher_pct'], 1)} | {pm(p['ref_lower_pct'], 1)} |")
    if unheld:
        lines += ["", f"No held peak (no score kept for {hold} frames), left out of the table:",
                  *[f"- {u}" for u in unheld]]
    path.write_text("\n".join(lines) + "\n")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, default=REPO / "output" / "paper",
                    help="holds runs/ and reference/; the analyses go to <out>/reba")
    ap.add_argument("--reference", type=Path, default=None, help="default <out>/reference")
    ap.add_argument("--runs", nargs="+", default=RUNS)
    args = ap.parse_args()
    use_settings(COMFI)
    from rtcosmik_paper import reba as ra
    reference = args.reference or args.out / "reference"
    status = 0
    for arm in args.runs:
        trials = trials_of(args.out / "runs", arm)
        if not trials:
            print(f"{arm}: no trials under {args.out / 'runs'}")
            status = 1
            continue
        done, failed = analyse(ra, reference, arm, trials, args.out / "reba" / arm)
        if not done:
            print(f"{arm}: none of the {len(trials)} trials could be scored, nothing written")
            status = 1
        else:
            print(f"{arm}: {done} trials -> {args.out / 'reba' / arm}"
                  + (f", {len(failed)} failed" if failed else ""), flush=True)
        for line in failed:
            print("  " + line)
    return status


if __name__ == "__main__":
    sys.exit(main())
