"""run_ocp_codegen.py --check checks the solver the settings run, unless told which.

Generation builds every backend and profile by default; checking them all
would call the documented install (one backend, one profile) stale.
"""
import importlib.util
import sys
from pathlib import Path

import pytest

from rtcosmik.config_loader import PRESETS, load_settings, settings

SCRIPT = Path(__file__).resolve().parents[2] / "scripts/python/core/run_ocp_codegen.py"


def checked(monkeypatch, *arguments, labels=False, **values):
    """The artefacts run_ocp_codegen.py --check would check, as (backend, profile),
    or their labels (``backend/profile/N<horizon>``), with the settings' ``values``
    replaced."""
    spec = importlib.util.spec_from_file_location("run_ocp_codegen", SCRIPT)
    script = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(script)
    seen = []
    load = script.load_settings

    def loaded(**kwargs):
        variant = load(**kwargs)
        for name, value in values.items():
            setattr(variant, name, value)
        return variant

    def do_check(todo, model, keys, hands=False):
        seen.extend(label if labels else (backend, profile)
                    for _, backend, profile, label in todo)
        return []

    monkeypatch.setattr(script, "load_settings", loaded)
    monkeypatch.setattr(script, "do_check", do_check)
    monkeypatch.setattr(script, "structural_model", lambda variant, hands=False: (None, []))
    monkeypatch.setattr(script.ocp_model, "fingerprint", lambda description: "")
    monkeypatch.setattr(script, "current_description", lambda *args: {})
    monkeypatch.setattr(sys, "argv", [str(SCRIPT), "--check", *arguments])
    try:
        script.main()
    except SystemExit as stop:
        assert not stop.code
    return set(seen)


def test_check_takes_the_configured_backend_and_profile(monkeypatch):
    assert checked(monkeypatch) == {(settings.mhe_backend, settings.mhe_profile)}


def test_check_takes_what_it_is_told(monkeypatch):
    assert checked(monkeypatch, "--backend", "both", "--profile", "accurate") == {
        ("fatrop", "accurate"), ("acados", "accurate")}


def test_check_takes_the_configured_preset_or_all_of_them(monkeypatch):
    def horizons(*arguments):
        return {label.rsplit("/", 1)[1] for label in checked(monkeypatch, *arguments, labels=True)}
    # ./rtcosmik setup generates the settings' preset only.
    assert horizons() == {f"N{settings.N}"}
    every = {f"N{load_settings(preset=preset).N}" for preset in PRESETS}
    assert len(every) > 1 and horizons("--preset", "all") == every


@pytest.mark.parametrize("estimator", [None, "fah"])
@pytest.mark.parametrize("backend", ["acados", "fatrop", "both"])
def test_the_hands_solver_is_checked_when_the_settings_estimate_hands(monkeypatch, estimator, backend):
    # Its own artefact beside each of the body's, for every backend and preset.
    labels = checked(monkeypatch, "--backend", backend, "--preset", "all", labels=True,
                     hand_estimator=estimator)
    hands = {label for label in labels if label.startswith("hands/")}
    body = labels - hands
    assert len(body) == len(PRESETS) * (2 if backend == "both" else 1)
    assert hands == ({f"hands/{label}" for label in body} if estimator else set())
