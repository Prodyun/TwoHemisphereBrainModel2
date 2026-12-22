"""Write results/morning_report.md: what ran overnight, how long it took, and earlier vs calibrated results.

    python scripts/morning_report.py

Safe to run at any time (also while steps are still running): it only reads results and writes one file.
"""
import json
import re
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
R = ROOT / "results"
PIPE = R / "pipeline"


def first_table(path: Path, heading: str | None = None) -> str:
    """The first markdown table in a file (or the first one after a heading containing `heading`)."""
    if not path.exists():
        return f"_not available yet ({path.relative_to(ROOT).as_posix()})_\n"
    lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
    start = 0
    if heading:
        for i, ln in enumerate(lines):
            if ln.startswith("#") and heading.lower() in ln.lower():
                start = i
                break
    out, inside = [], False
    for ln in lines[start:]:
        if ln.startswith("|"):
            out.append(ln)
            inside = True
        elif inside:
            break
    return ("\n".join(out) + "\n") if out else "_no table found_\n"


def lines_matching(path: Path, pattern: str) -> str:
    if not path.exists():
        return f"_not available yet ({path.relative_to(ROOT).as_posix()})_\n"
    hits = [ln for ln in path.read_text(encoding="utf-8", errors="replace").splitlines() if re.search(pattern, ln)]
    return ("\n".join(hits) + "\n") if hits else "_nothing matched_\n"


def steps_table() -> str:
    q = PIPE / "queue_night0.json"
    if not q.exists():
        return "_no queue_\n"
    rows = ["| Step | Tier | Result | Time / note |", "|---|---|---|---|"]
    for s in json.loads(q.read_text(encoding="utf-8")):
        n = s["name"]
        for kind, label in (("done", "✅ done"), ("failed", "❌ failed"), ("skipped", "⏭ skipped (deadline)")):
            f = PIPE / f"night_{n}.{kind}"
            if f.exists():
                rows.append(f"| {n} | {s.get('tier', '')} | {label} | {f.read_text().strip()} |")
                break
        else:
            running = (PIPE / "night_status.txt").exists() and n in (PIPE / "night_status.txt").read_text()
            rows.append(f"| {n} | {s.get('tier', '')} | {'⏳ running' if running else '… waiting'} | est. {s.get('est_min')} min |")
    return "\n".join(rows) + "\n"


def downloads() -> str:
    st = R / "downloads" / "status.json"
    if not st.exists():
        return "_downloader has not reported yet_\n"
    d = json.loads(st.read_text(encoding="utf-8"))
    rows = ["| Dataset | State | Files | Size (GB) | Note |", "|---|---|---|---|---|"]
    for name, v in d.items():
        rows.append(f"| {name} | {v.get('state')} | {v.get('files', '')} | {v.get('gb', '')} | {v.get('note', '')} |")
    return "\n".join(rows) + "\n"


def main() -> None:
    now = datetime.now()
    status = (PIPE / "night_status.txt").read_text().strip() if (PIPE / "night_status.txt").exists() else "?"
    power = json.loads((PIPE / "power_backup.json").read_text()) if (PIPE / "power_backup.json").exists() else {}
    parts = [
        f"# Morning report ({now:%Y-%m-%d %H:%M})\n",
        f"**Status now:** {status}\n",
        "Everything here is a model result, not clinical proof. 'Earlier' = before the 2026-11-27 calibration;"
        " 'calibrated' = tonight's re-run.\n",
        "## 1. What ran overnight\n", steps_table(),
        "## 2. Help from the healthy hemisphere (connected minus split, points)\n",
        "**Earlier settings**\n", first_table(R / "figures_main" / "summary.md"),
        "\n**Calibrated (tonight)**\n", first_table(R / "figures_calibrated" / "summary.md"),
        "\n## 3. All 360 start areas (support map)\n",
        "**Earlier (3 seeds)**\n", first_table(R / "support_map" / "support_summary.md"),
        "\n**Calibrated (5 seeds)**\n", first_table(R / "support_map_calibrated" / "support_summary.md"),
        "\n**Calibrated (10 seeds, if it ran)**\n", first_table(R / "support_map_calibrated_10seeds" / "support_summary.md"),
        "\n## 4. Trial checks (does the model reproduce real trials?)\n",
        "**Earlier**\n", first_table(R / "validation" / "report.md"),
        "\n**Calibrated**\n", first_table(R / "validation_calibrated" / "report.md"),
        "\n## 5. AI Help Predictor: original vs calibrated (new, separate model)\n",
        "**Original (frozen, earlier settings)**\n", first_table(R / "help_model" / "report.md"),
        "\n**Calibrated, 1 seed**\n", first_table(R / "models" / "help_calibrated" / "report.md"),
        "\n**Calibrated, 2 seeds (if it ran)**\n", first_table(R / "models" / "help_calibrated_2seeds" / "report.md"),
        "\n## 6. Hemisphere Help Atlas (which diseases, areas and severities the other side helps)\n",
        first_table(R / "help_atlas" / "summary.md"),
        "\n**By severity**\n", first_table(R / "help_atlas" / "summary.md", "by severity"),
        "\n**By damaged side**\n", first_table(R / "help_atlas" / "summary.md", "by damaged side"),
        "\n## 7. EEG brain-health model on real EEG (M2, ds004504)\n",
        first_table(R / "models" / "eeg_health" / "report.md"),
        "\n## 8. Downloads (real open datasets, in external/)\n", downloads(),
        "\n## 9. Power settings\n",
        f"Saved at {power.get('saved_at', '?')}; restored: {power.get('restored', False)}.\n",
        "\nFull logs: results/pipeline/night_log.txt and results/pipeline/night_<step>.log\n",
    ]
    (R / "morning_report.md").write_text("\n".join(parts), encoding="utf-8")
    print("wrote results/morning_report.md")


if __name__ == "__main__":
    main()
