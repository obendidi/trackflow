"""Answer definitions and scoring of scripts/eval_agent.py (no dataset, no agent calls)."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parent.parent / "scripts" / "eval_agent.py"


@pytest.fixture(scope="module")
def ea():
    spec = importlib.util.spec_from_file_location("eval_agent", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    sys.modules["eval_agent"] = module  # dataclasses resolve annotations through sys.modules
    spec.loader.exec_module(module)
    return module


def test_answers_follow_the_question_definitions(ea) -> None:
    clip = ea.Clip("synthetic", Path("."), fps=10.0, width=100, height=100, n_frames=20)
    boxes = []
    for f in range(20):  # track 1 walks left to right across x=50; track 2 stands still
        x = 10.0 + 4.0 * f
        boxes.append(ea.Box(f, 1, x - 5, 25.0, x + 5, 45.0, visible=True))  # feet above the zone
        boxes.append(ea.Box(f, 2, 15.0, 70.0, 25.0, 90.0, visible=f < 10))
    vertical = ea.CountingLine("vertical", (50.0, 0.0), (50.0, 100.0))
    events = ea.crossings(boxes, [vertical], clip.fps)
    ans = ea.answers_for(boxes, events, clip, rect=(0, 50, 50, 100))

    # Walking right across a line drawn top to bottom is the `out` side of its direction.
    assert (ans["line_in:vertical"], ans["line_out:vertical"]) == (0.0, 1.0)
    # x passes 50 at 1.1 s; the crossing is counted once the 0.3 s hold completes
    assert ans["first_cross:vertical"] == pytest.approx(1.5)
    assert ans["unique_people:all"] == 2.0
    assert ans["unique_people:second_half"] == 1.0  # track 2 is hidden after 1 s
    assert ans["peak_people"] == 2.0
    assert ans["zone_visitors"] == 1.0  # only track 2's foot point is inside the zone
    assert ans["zone_mean_dwell_s"] == pytest.approx(2.0)  # occluded frames still count


def test_tolerances_and_intervals(ea) -> None:
    assert ea.correct(11.0, 10.0, "count") and not ea.correct(12.0, 10.0, "count")
    assert ea.correct(55.0, 50.0, "count") and not ea.correct(56.0, 50.0, "count")
    assert ea.correct(4.9, 4.0, "seconds") and not ea.correct(5.1, 4.0, "seconds")
    assert not ea.correct(None, 3.0, "count")
    lo, hi = ea.wilson(60, 60)
    assert hi == pytest.approx(1.0) and 0.93 < lo < 0.95
