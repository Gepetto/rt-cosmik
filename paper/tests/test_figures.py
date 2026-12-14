"""The figures choose what the paper shows."""
import importlib.util
from pathlib import Path

PAPER = Path(__file__).resolve().parents[1]


def test_fig5_shows_the_participant_closest_to_the_median_advantage():
    spec = importlib.util.spec_from_file_location("fig_traces", PAPER / "scripts" / "fig_traces.py")
    fig_traces = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(fig_traces)
    gains = fig_traces.advantages(PAPER / "results" / "table1")
    assert len(gains) == 18
    median = sorted(gains.values())[8:10]
    chosen = min(sorted(gains), key=lambda p: abs(gains[p] - sum(median) / 2))
    assert chosen == "1012" and round(gains[chosen], 1) == 84.7
