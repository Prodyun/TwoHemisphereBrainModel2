"""The Hemisphere Help Atlas: for every disease profile, start area and severity, does the other hemisphere help?

Each case is one patient made exactly as the Clinic makes it (CareService.config_for). Three plans run on the same
patient and noise seed:
  standard  the profile's first plan (practice), connected brain
  split     the same plan with the corpus callosum cut (the control)
  helped    standard + exciting the healthy-side mirror area (strength 0.5)

Per case:
  help        = standard - split       (final function, points): what the bridge itself gives
  stim_gain   = helped - standard      (points): what exciting the healthy partner adds
  verdict     = helps / no effect / harms (|help| <= 0.5 points = no effect)
  helpers     = the top 3 healthy-side areas carrying the help (help_pathways.trace on the standard run)
Simulation outputs only; nothing in data/ is read for writing.
"""
from __future__ import annotations

import numpy as np

from . import diseases as registry
from .help_pathways import trace
from .patient import deep_merge
from .planning import healthy_for
from .simulation.outcome import run_patient

THRESH = 0.5  # points: smaller differences count as "no effect"


def verdict(x: float) -> str:
    return "helps" if x > THRESH else ("harms" if x < -THRESH else "no effect")


def build_case(service, disease: str, area: str | None, severity: float, seed: int) -> dict:
    """Configs for the three plans of one case (built in the main process; cheap)."""
    cfg, patient = service.config_for(area, severity, disease)
    cfg = deep_merge(cfg, {"seed": int(seed)})
    profile = registry.get(disease) or {}
    plans = registry.plan_list(cfg, profile) if profile.get("plans") else [("standard_care", "Practice", cfg)]
    standard = next((p for k, _, p in plans if k != "split"), cfg)
    side = cfg["lesion"]["hemisphere"]
    on_side = {k: v for k, v in cfg["lesion"]["damage_map"].items() if k.startswith("L_" if side == "left" else "R_")}
    epicentre = max(on_side, key=on_side.get)
    mirror = ("R_" if side == "left" else "L_") + epicentre[2:]
    existing = standard.get("stimulation", {}).get("targets", []) or []
    helped = deep_merge(standard, {"stimulation": {"targets": existing + [{"area": mirror, "strength": 0.5}]}})
    split = deep_merge(standard, {"corpus_callosum": {"strength": 0.0}})
    return {"disease": disease, "area": area or epicentre, "epicentre": epicentre, "side": side,
            "severity": float(severity), "seed": int(seed), "mirror": mirror,
            "standard": standard, "split": split, "helped": helped}


def run_case(case: dict) -> dict:
    """Run one case's three plans (safe in a worker process)."""
    out = {k: case[k] for k in ("disease", "area", "epicentre", "side", "severity", "seed", "mirror")}
    res = {}
    for key in ("standard", "split", "helped"):
        plan = case[key]
        m, run = run_patient(plan, healthy_for(plan))
        res[key] = m
        if key == "standard":
            try:
                out["helpers"] = [h["area"] for h in trace(plan, run, top=3)["helpers"]][:3]
            except Exception:  # tracing is a bonus; never lose the case for it
                out["helpers"] = []
    for key, m in res.items():
        out[f"{key}_final"] = round(float(m["final_function"]), 4)
        out[f"{key}_weeks"] = m["weeks_to_goal"]
        out[f"{key}_lowest"] = round(float(m["lowest_function"]), 4)
    out["help"] = round(100 * (out["standard_final"] - out["split_final"]), 2)
    out["stim_gain"] = round(100 * (out["helped_final"] - out["standard_final"]), 2)
    out["verdict"] = verdict(out["help"])
    return out


def bootstrap_ci(x, n: int = 2000, seed: int = 0) -> tuple[float, float, float]:
    x = np.asarray(x, float)
    if len(x) == 0:
        return (float("nan"),) * 3
    rng = np.random.default_rng(seed)
    means = rng.choice(x, size=(n, len(x)), replace=True).mean(axis=1)
    return float(x.mean()), float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))
