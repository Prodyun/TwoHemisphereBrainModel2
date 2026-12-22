"""Fast checks for the overnight tools (no simulations)."""
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from brain_model.help_atlas import THRESH, bootstrap_ci, verdict  # noqa: E402


def test_verdict_thresholds():
    assert verdict(THRESH + 0.1) == "helps"
    assert verdict(-THRESH - 0.1) == "harms"
    assert verdict(0.0) == "no effect"


def test_bootstrap_ci_brackets_mean():
    m, lo, hi = bootstrap_ci(np.arange(20.0))
    assert lo <= m <= hi and abs(m - 9.5) < 1e-9


def test_pick_areas_both_sides():
    import help_atlas
    names = [f"L_a{i}" for i in range(10)] + [f"R_a{i}" for i in range(10)]
    out = help_atlas.pick_areas(names, 3)
    assert sum(n.startswith("L_") for n in out) == 3 and sum(n.startswith("R_") for n in out) == 3


def test_night_queue_is_valid():
    q = ROOT / "results" / "pipeline" / "queue_night0.json"
    if not q.exists():
        return
    steps = json.loads(q.read_text())
    names = [s["name"] for s in steps]
    assert len(names) == len(set(names))
    for s in steps:
        assert {"name", "cmd", "output", "est_min"} <= set(s)
        assert (ROOT / s["cmd"][0]).exists()


def test_arc_filter_keeps_only_needed_files():
    import fetch_open_data as f
    assert f.arc_keep("ds004884/participants.tsv")
    assert f.arc_keep("ds004884/derivatives/lesion_masks/sub-1/ses-1/anat/x_mask.nii.gz")
    assert f.arc_keep("ds004884/sub-1/ses-1/anat/sub-1_ses-1_T1w.nii.gz")
    assert not f.arc_keep("ds004884/sub-1/ses-1/func/sub-1_ses-1_task-rest_bold.nii.gz")
