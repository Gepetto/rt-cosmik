#!/usr/bin/env python3
"""Generate the MHE-IK optimal control problem ahead of time, for either backend.

Both backends bake the human's forward kinematics into generated code, so both
used to regenerate whenever a new person was calibrated -- 20-40 s, in the middle
of a live session, inside whichever process happened to need it. The OCP is now
parameterized by the subject's geometry (segment lengths and marker offsets), so
one generated artefact serves everybody and this script produces it once:

    python3 scripts/python/core/run_ocp_codegen.py                # both backends
    python3 scripts/python/core/run_ocp_codegen.py --backend acados
    python3 scripts/python/core/run_ocp_codegen.py --check        # verify the configured one

It generates the solver of every preset (``settings.preset``: their horizons
differ), from the settings with each preset in turn; ``--preset`` limits it to
one, as ``./rtcosmik setup`` does with the settings'. Artefacts land under
``<repo>/ocp/<backend>/<profile>/N<N>/`` (override the root with
RTCOSMIK_OCP_DIR), each beside an ``ocp_manifest.json`` recording exactly what
it was generated from. When the settings estimate hands (``hand_estimator``),
the model with the hands' chains gets its own solvers too, under
``ocp/hands/``, generated and checked like the body's.
The pipeline refuses to load an artefact whose manifest does not match the
running configuration, because the alternative is a solver that runs happily on
the wrong skeleton.

Run this after changing anything the OCP bakes in: the estimated markers
(``marker_names``), N, the URDF, or the marker-to-joint mapping -- plus dt for
acados, which bakes it into the discrete dynamics (fatrop takes dt as a runtime
input, so its artefact survives a framerate change). ``--check`` tells you
whether you need to, and is what CI should call: without --backend, --profile
or --preset it checks the solver the settings run (``mhe_backend``,
``mhe_profile``, ``preset``). The tracked subset
(``keys_to_track_list``) is not baked in: the OCP is generated for every
estimated marker and weights the untracked ones out at runtime.
"""
import argparse
import os
import sys
import time
from pathlib import Path

SRC_ROOT = Path(__file__).resolve().parents[3] / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from rtcosmik.config_loader import PRESETS, load_settings, settings as configured
from rtcosmik.hands.stream import HAND_MARKERS
from rtcosmik.ik import ocp_model
from rtcosmik.ik.ik import RT_SWIKA_ACADOS, RT_SWIKA_FATROP


def structural_model(settings, hands=False):
    """The model to generate from: right structure, placeholder numbers;
    ``hands``, with the hands' chains and their markers."""
    model = ocp_model.build_structural_model(settings, hands=hands)
    keys = list(settings.marker_names) + (list(HAND_MARKERS) if hands else [])
    missing = [k for k in keys if not model.existFrame(k)]
    if missing:
        raise SystemExit(
            f"markers {missing} are in settings.marker_names but are not "
            "registered frames. The OCP is generated for every estimated marker, "
            "each needing a frame -- fix the marker mapping or marker_names "
            "before generating.")
    return model, keys


def current_description(settings, model, keys, backend, profile, hands=False):
    """What this backend bakes in.

    fatrop takes dt as a runtime input, so its artefact stays valid across a
    framerate change; acados bakes dt into the discrete dynamics and does not.
    With ``hands``, fatrop's OCP takes a marker weight per node.
    """
    _, _, _, joint_ids, frame_ids = ocp_model.parameterize(model, keys)
    dt = settings.dt if backend == "acados" else None
    cls = RT_SWIKA_ACADOS if backend == "acados" else RT_SWIKA_FATROP
    options = {**cls.DEFAULT_SOLVER_OPTIONS,
               **ocp_model.profile_options(backend, profile)}
    return ocp_model.describe(model, keys, settings.N, dt, True,
                              joint_ids, frame_ids, solver_options=options,
                              node_weights=hands and backend == "fatrop",
                              unit_quaternion=backend == "fatrop")


def artefacts(variants, backends, profiles, hands=False):
    """Each artefact to generate once: ``(settings, backend, profile, label)``;
    ``hands``, the model with the hands' chains.

    Presets that give the same horizon share their artefact.
    """
    seen, found = set(), []
    for settings in variants:
        for backend in backends:
            for profile in profiles:
                directory = ocp_model.backend_dir(backend, settings, profile, hands=hands)
                if directory not in seen:
                    seen.add(directory)
                    found.append((settings, backend, profile,
                                  f"{'hands/' if hands else ''}{backend}/{profile}/N{settings.N}"))
    return found


def do_check(todo, model, keys, hands=False):
    """Report whether each artefact matches the configuration."""
    stale = []
    for settings, backend, profile, label in todo:
        directory = ocp_model.backend_dir(backend, settings, profile, hands=hands)
        try:
            ocp_model.check_manifest(
                directory, current_description(settings, model, keys, backend, profile, hands),
                backend)
            print(f"  {label}: up to date")
        except RuntimeError as exc:
            stale.append(label)
            print(f"  {label}: STALE")
            for line in str(exc).splitlines()[1:]:
                print(f"  {line}")
    return stale


def generate_fatrop(settings, model, keys, profile, hands=False):
    directory = ocp_model.backend_dir("fatrop", settings, profile, hands=hands)
    options = {**RT_SWIKA_FATROP.DEFAULT_SOLVER_OPTIONS,
               **ocp_model.profile_options("fatrop", profile)}
    os.makedirs(directory, exist_ok=True)
    print(f"  building the OCP ({model.nq} dof, {len(keys)} markers, N={settings.N}) ...")
    started = time.time()
    solver = RT_SWIKA_FATROP(model, keys, settings.N,
                             export_dir=directory,
                             solver_options=options, node_weights=hands)
    print(f"    {solver.n_params} geometry parameters, {time.time()-started:.1f} s")
    print("  compiling ...")
    started = time.time()
    library = solver.compile_Ccode(directory)
    print(f"    {library} ({os.path.getsize(library)/1e6:.1f} MB, "
          f"{time.time()-started:.1f} s)")
    ocp_model.write_manifest(directory, solver.describe(), "fatrop",
                             extra={"library": os.path.basename(library)})
    return directory


def generate_acados(settings, model, keys, profile, hands=False):
    directory = ocp_model.backend_dir("acados", settings, profile, hands=hands)
    options = {**RT_SWIKA_ACADOS.DEFAULT_SOLVER_OPTIONS,
               **ocp_model.profile_options("acados", profile)}
    os.makedirs(directory, exist_ok=True)
    print(f"  generating and compiling ({model.nq} dof, {len(keys)} markers, "
          f"N={settings.N}, dt={settings.dt}) ...")
    started = time.time()
    solver = RT_SWIKA_ACADOS(model, keys, settings.N, settings.dt, build=True,
                             export_dir=directory,
                             acados_source_dir=settings.acados_source_dir,
                             solver_options=options)
    print(f"    {solver.n_params} geometry parameters, {time.time()-started:.1f} s")
    return directory


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--backend", choices=["fatrop", "acados", "both"], default=None,
                        help="which OCP to generate (default both) or to check "
                             "(default the configured one, settings.mhe_backend)")
    parser.add_argument("--profile", choices=["realtime", "accurate", "both"], default=None,
                        help="which speed/accuracy profile to generate (default both; "
                             "each is a separate artefact) or to check (default the "
                             "configured one, settings.mhe_profile)")
    parser.add_argument("--preset", choices=[*PRESETS, "all"], default=None,
                        help="whose horizon to generate (default all: every preset's) or to "
                             "check (default the configured one, settings.preset)")
    parser.add_argument("--check", action="store_true",
                        help="only report whether the artefacts are up to date; "
                             "exits non-zero if any is stale")
    args = parser.parse_args()
    # Generating builds everything by default; checking, what the settings run,
    # so what ./rtcosmik setup generates checks clean.
    backend = args.backend or (configured.mhe_backend if args.check else "both")
    profile = args.profile or (configured.mhe_profile if args.check else "both")
    preset = args.preset or (configured.preset if args.check else "all")

    backends = ["fatrop", "acados"] if backend == "both" else [backend]
    profiles = ["realtime", "accurate"] if profile == "both" else [profile]

    presets = list(PRESETS) if preset == "all" else [preset]
    variants = [load_settings(preset=preset) for preset in presets]
    todo = artefacts(variants, backends, profiles)
    hand_todo = (artefacts(variants, backends, profiles, hands=True)
                 if variants[0].hand_estimator is not None else [])

    print("Structural model: topology only, no subject data needed")
    model, keys = structural_model(variants[0])
    hand_model, hand_keys = structural_model(variants[0], hands=True) if hand_todo else (None, [])
    for group, group_model, group_keys, hands in ((todo, model, keys, False),
                                                  (hand_todo, hand_model, hand_keys, True)):
        for settings, backend, profile, label in group:
            digest = ocp_model.fingerprint(
                current_description(settings, group_model, group_keys, backend, profile, hands))
            print(f"  {label}: {digest[:16]}... "
                  f"{ocp_model.profile_options(backend, profile)}")
    print(f"  artefacts under {ocp_model.artifact_root(variants[0])}\n")

    if args.check:
        print("Checking:")
        stale = (do_check(todo, model, keys)
                 + (do_check(hand_todo, hand_model, hand_keys, hands=True) if hand_todo else []))
        if stale:
            print(f"\nStale: {', '.join(stale)}. Regenerate before running.")
            return 1
        print("\nAll generated OCPs match the current configuration.")
        return 0

    for settings, backend, profile, label in todo:
        print(f"{label}:")
        try:
            directory = (generate_fatrop(settings, model, keys, profile)
                         if backend == "fatrop"
                         else generate_acados(settings, model, keys, profile))
        except ImportError as exc:
            print(f"  skipped: {exc}")
            continue
        print(f"  manifest written to {directory}\n")
    for settings, backend, profile, label in hand_todo:
        print(f"{label}:")
        generate = generate_fatrop if backend == "fatrop" else generate_acados
        try:
            directory = generate(settings, hand_model, hand_keys, profile, hands=True)
        except ImportError as exc:
            print(f"  skipped: {exc}")
            continue
        print(f"  manifest written to {directory}\n")

    print("Done. The pipeline will reuse these; it refuses to load one whose "
          "manifest\nno longer matches the configuration, so re-run this after "
          "changing N, dt,\nthe estimated markers (marker_names), or the model.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
