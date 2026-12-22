"""The Hemisphere Help Atlas: where, for which disease and how much does the other hemisphere help?

    python scripts/help_atlas.py --quick        # 2 diseases x 2 areas x 1 severity (a check, a few minutes)
    python scripts/help_atlas.py                # every disease profile x areas on both sides x 3 severities x 2 seeds

Every case runs the connected brain, the split brain (control) and "excite the healthy mirror area"
(src/brain_model/help_atlas.py). Finished cases are saved at once to results/help_atlas/rows.jsonl, so a stopped run
continues where it left off. Writes summary.md, atlas.csv and help_atlas.png. Simulation outputs only.
"""
import argparse
import json
import os
import sys
from collections import Counter
from multiprocessing import Pool
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
os.chdir(ROOT)

import numpy as np  # noqa: E402

from brain_model import diseases as registry  # noqa: E402
from brain_model.care_service import CareService  # noqa: E402
from brain_model.hcp import load_hcp_brain  # noqa: E402
from brain_model.help_atlas import bootstrap_ci, build_case, run_case, verdict  # noqa: E402
from brain_model.utils import load_config  # noqa: E402


def case_key(d, a, s, seed):
    return f"{d}|{a}|{s:.2f}|{seed}"


def pick_areas(names: list[str], per_side: int) -> list[str]:
    left = sorted(n for n in names if n.startswith("L_"))
    right = sorted(n for n in names if n.startswith("R_"))
    idx = np.linspace(0, len(left) - 1, per_side).round().astype(int)
    return [left[i] for i in idx] + [right[i] for i in idx]


def plan_cases(per_side: int, severities: list[float], seeds: int, only: list[str] | None) -> list[tuple]:
    names = [str(n) for n in load_hcp_brain().names]
    spread = pick_areas(names, per_side)
    out = []
    for name, prof in sorted(registry.profiles().items()):
        if only and name not in only:
            continue
        mode = prof.get("seed", {}).get("mode", "clicked")
        if mode == "clicked":
            areas = spread
        else:  # a fixed seed pattern: run it on each side
            first = str(next(iter(prof["seed"]["areas"])))
            areas = ["L_" + first, "R_" + first]
        sl = next((s for s in prof.get("sliders", []) if s.get("key") == "severity"), {})
        lo, hi = float(sl.get("min", 0.3)), float(sl.get("max", 0.95))
        for a in areas:
            for s in severities:
                s2 = float(min(max(s, lo), hi))
                for seed in range(seeds):
                    out.append((name, a, s2, seed))
    seen, uniq = set(), []
    for c in out:
        k = case_key(*c)
        if k not in seen:
            seen.add(k)
            uniq.append(c)
    return uniq


_SERVICE = None


def worker(spec):
    global _SERVICE
    if _SERVICE is None:
        _SERVICE = CareService(load_config("configs/hcp.yaml"), load_config("configs/care.yaml"), model_file=Path("none"))
    d, a, s, seed = spec
    try:
        return run_case(build_case(_SERVICE, d, a, s, seed))
    except Exception as e:
        return {"disease": d, "area": a, "severity": s, "seed": seed, "error": str(e)[:300]}


def summarise(rows: list[dict], out: Path) -> None:
    ok = [r for r in rows if "error" not in r]
    lines = ["# Hemisphere Help Atlas", "",
             "Help = final function with the corpus callosum minus the split brain (points). Stim gain = exciting the",
             "healthy mirror area minus practice alone. Each case = one start area x severity (seeds averaged).",
             "Model results, not clinical proof.", "",
             "| Disease | Cases | Mean help | 95% CI | Helps | No effect | Harms | Stim gain (mean) | Most common helpers |",
             "|---|---|---|---|---|---|---|---|---|"]
    by_d: dict = {}
    for r in ok:
        by_d.setdefault(r["disease"], []).append(r)
    table = []
    for d, rs in sorted(by_d.items()):
        cases: dict = {}
        for r in rs:
            cases.setdefault((r["area"], r["severity"]), []).append(r)
        helps = [float(np.mean([x["help"] for x in v])) for v in cases.values()]
        stims = [float(np.mean([x["stim_gain"] for x in v])) for v in cases.values()]
        m, lo, hi = bootstrap_ci(helps)
        v = Counter(verdict(h) for h in helps)
        top = Counter(h for r in rs for h in r.get("helpers", [])).most_common(3)
        lines.append(f"| {d} | {len(helps)} | {m:+.1f} | {lo:+.1f} to {hi:+.1f} | {v['helps']} | {v['no effect']} | "
                     f"{v['harms']} | {np.mean(stims):+.1f} | {', '.join(t for t, _ in top)} |")
        for (a, s), vv in cases.items():
            table.append({"disease": d, "area": a, "side": vv[0]["side"], "severity": s,
                          "help": round(float(np.mean([x["help"] for x in vv])), 2),
                          "stim_gain": round(float(np.mean([x["stim_gain"] for x in vv])), 2),
                          "standard_final": round(float(np.mean([x["standard_final"] for x in vv])), 3),
                          "verdict": verdict(float(np.mean([x["help"] for x in vv]))),
                          "helpers": " ".join(vv[0].get("helpers", []))})
    lines += ["", "## Help by severity (Di Pino bimodal test: does help grow with damage?)", "",
              "| Disease | " + " | ".join(f"sev {s:.2f}" for s in sorted({t['severity'] for t in table})) + " |",
              "|---|" + "---|" * len({t['severity'] for t in table})]
    sevs = sorted({t["severity"] for t in table})
    for d in sorted(by_d):
        cells = []
        for s in sevs:
            x = [t["help"] for t in table if t["disease"] == d and t["severity"] == s]
            cells.append(f"{np.mean(x):+.1f}" if x else "")
        lines.append(f"| {d} | " + " | ".join(cells) + " |")
    lines += ["", "## Help by damaged side", "", "| Disease | Left damaged | Right damaged |", "|---|---|---|"]
    for d in sorted(by_d):
        lv = [t["help"] for t in table if t["disease"] == d and t["side"] == "left"]
        rv = [t["help"] for t in table if t["disease"] == d and t["side"] == "right"]
        lines.append(f"| {d} | {np.mean(lv):+.1f} | {np.mean(rv):+.1f} |" if lv and rv else
                     f"| {d} | {np.mean(lv) if lv else float('nan'):+.1f} | {np.mean(rv) if rv else float('nan'):+.1f} |")
    errs = [r for r in rows if "error" in r]
    if errs:
        lines += ["", f"**{len(errs)} cases failed**, e.g. {errs[0]['disease']} {errs[0]['area']}: {errs[0]['error']}"]
    (out / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    if table:
        import csv
        with open(out / "atlas.csv", "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(table[0]))
            w.writeheader()
            w.writerows(table)
        try:
            import matplotlib
            matplotlib.use("Agg")
            import matplotlib.pyplot as plt
            ds = sorted(by_d)
            grid = np.array([[np.mean([t["help"] for t in table if t["disease"] == d and t["severity"] == s] or [np.nan])
                              for s in sevs] for d in ds])
            fig, ax = plt.subplots(figsize=(1.6 + 1.1 * len(sevs), 0.5 * len(ds) + 1.5))
            lim = np.nanmax(np.abs(grid)) or 1
            im = ax.imshow(grid, cmap="RdBu", vmin=-lim, vmax=lim, aspect="auto")
            ax.set_xticks(range(len(sevs)), [f"{s:.2f}" for s in sevs])
            ax.set_yticks(range(len(ds)), ds)
            ax.set_xlabel("severity")
            for i in range(len(ds)):
                for j in range(len(sevs)):
                    if not np.isnan(grid[i, j]):
                        ax.text(j, i, f"{grid[i, j]:+.1f}", ha="center", va="center", fontsize=8)
            fig.colorbar(im, ax=ax, label="help from the other hemisphere (points)")
            ax.set_title("Hemisphere Help Atlas (connected minus split)")
            fig.tight_layout()
            fig.savefig(out / "help_atlas.png", dpi=150)
        except Exception as e:
            print("figure skipped:", e)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--per-side", type=int, default=15)
    ap.add_argument("--severities", type=float, nargs="+", default=[0.5, 0.7, 0.9])
    ap.add_argument("--seeds", type=int, default=2)
    ap.add_argument("--only", nargs="+")
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 2))
    ap.add_argument("--out", default="results/help_atlas")
    args = ap.parse_args()
    if args.quick:
        args.per_side, args.severities, args.seeds = 1, [0.9], 1
        args.only = args.only or ["stroke", "als"]
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    path = out / "rows.jsonl"
    rows = [json.loads(ln) for ln in path.read_text(encoding="utf-8").splitlines() if ln.strip()] if path.exists() else []
    done = {case_key(r["disease"], r["area"], r["severity"], r["seed"]) for r in rows if "error" not in r}
    rows = [r for r in rows if "error" not in r]
    todo = [c for c in plan_cases(args.per_side, args.severities, args.seeds, args.only) if case_key(*c) not in done]
    print(f"{len(done)} cases done, {len(todo)} to run", flush=True)
    with open(path, "a", encoding="utf-8") as f, Pool(args.workers) as pool:
        for i, r in enumerate(pool.imap_unordered(worker, todo, chunksize=1), 1):
            f.write(json.dumps(r) + "\n")
            f.flush()
            rows.append(r)
            if i % 25 == 0 or i == len(todo):
                print(f"  {i}/{len(todo)}", flush=True)
    summarise(rows, out)
    print(f"wrote {out / 'summary.md'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
