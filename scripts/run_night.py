"""Overnight job queue: runs a list of steps unattended, one after another, and never cuts a step in half.

    python scripts/run_night.py --queue results/pipeline/queue_night0.json

- The queue is a JSON list of steps: {"name", "cmd": [script, args...], "output": file that proves it finished,
  "est_min": estimated minutes, "tier": "A"/"B"/"C"}. It is re-read before every step, so steps can be appended
  while it runs.
- A finished step is skipped next time (resume after a reboot). A failed step is logged and the next one still runs.
- Deadline guard: a NEW step starts only if now + its estimate is before the deadline (default 11:00).
  A step that is already running is always allowed to finish.
- At the end: writes the morning report and, once the downloads are done (or the deadline has passed), restores the
  saved power settings (scripts/night_power.py).

Progress: results/pipeline/night_status.txt and results/pipeline/night_log.txt.
Started by scripts/start_night_tasks.ps1 as a Windows scheduled task, so it does not depend on Claude or VS Code.
"""
import argparse
import json
import os
import subprocess
import sys
import time
from datetime import datetime, timedelta
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from run_pipeline import stay_awake, _alive  # noqa: E402  (same folder; reuse the proven helpers)

ROOT = Path(__file__).resolve().parents[1]
PIPE = ROOT / "results" / "pipeline"
DL_DONE = ROOT / "results" / "downloads" / "DONE"


def say(msg: str) -> None:
    line = f"[{datetime.now():%Y-%m-%d %H:%M:%S}] {msg}"
    print(line, flush=True)
    with open(PIPE / "night_log.txt", "a", encoding="utf-8") as f:
        f.write(line + "\n")


def status(msg: str) -> None:
    (PIPE / "night_status.txt").write_text(f"{datetime.now():%Y-%m-%d %H:%M:%S}  {msg}\n", encoding="utf-8")


def deadline_from(text: str) -> datetime:
    hh, mm = (int(x) for x in text.split(":"))
    now = datetime.now()
    d = now.replace(hour=hh, minute=mm, second=0, microsecond=0)
    return d if d > now else d + timedelta(days=1)


def load_queue(path: Path) -> list[dict]:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception as e:  # a half-written file while Claude appends: try again shortly
        say(f"could not read queue ({e}); retrying in 10 s")
        time.sleep(10)
        return json.loads(path.read_text(encoding="utf-8"))


def run_step(step: dict, env: dict) -> bool:
    log_path = PIPE / f"night_{step['name']}.log"
    with open(log_path, "a", encoding="utf-8") as log:
        proc = subprocess.run([sys.executable, *step["cmd"]], cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT)
    out = ROOT / step["output"]
    return proc.returncode == 0 and out.exists()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--queue", default="results/pipeline/queue_night0.json")
    ap.add_argument("--deadline", default=None, help="HH:MM; default = the 'deadline' saved in state, else 11:00")
    args = ap.parse_args()
    PIPE.mkdir(parents=True, exist_ok=True)
    qpath = ROOT / args.queue
    state_path = PIPE / "night_state.json"
    state = json.loads(state_path.read_text()) if state_path.exists() else {}
    if "deadline" not in state:  # fixed once, so a restart after midnight keeps the same morning deadline
        state["deadline"] = deadline_from(args.deadline or "11:00").isoformat(timespec="minutes")
        state_path.write_text(json.dumps(state, indent=1))
    deadline = datetime.fromisoformat(state["deadline"])
    if (PIPE / "NIGHT_DONE").exists():
        print("Night queue already finished (results/pipeline/NIGHT_DONE).")
        return

    lock = PIPE / "night.lock"
    try:
        fd = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
        os.write(fd, str(os.getpid()).encode())
        os.close(fd)
    except FileExistsError:
        pid = lock.read_text().strip()
        if pid.isdigit() and _alive(int(pid)):
            print(f"Already running (process {pid}).")
            return
        lock.write_text(str(os.getpid()))

    env = dict(os.environ, PYTHONUNBUFFERED="1", PYTHONPATH=str(ROOT / "src"))
    stay_awake(True)
    try:
        say(f"night queue started; no new step starts after it would end past {deadline:%Y-%m-%d %H:%M}")
        while True:
            queue = load_queue(qpath)
            todo = [s for s in queue if not (PIPE / f"night_{s['name']}.done").exists()
                    and not (PIPE / f"night_{s['name']}.failed").exists()
                    and not (PIPE / f"night_{s['name']}.skipped").exists()]
            if not todo:
                break
            step = todo[0]
            name = step["name"]
            finish = datetime.now() + timedelta(minutes=float(step.get("est_min", 30)))
            if finish > deadline and not step.get("always", False):
                say(f"{name}: SKIPPED (estimate {step.get('est_min')} min would end {finish:%H:%M}, past the deadline)")
                (PIPE / f"night_{name}.skipped").write_text(datetime.now().isoformat())
                continue
            status(f"running {name} (tier {step.get('tier', '?')}, est. {step.get('est_min')} min)")
            say(f"{name}: started (tier {step.get('tier', '?')}, est. {step.get('est_min')} min)")
            t0 = time.time()
            ok = run_step(step, env)
            mins = (time.time() - t0) / 60
            if ok:
                (PIPE / f"night_{name}.done").write_text(f"{datetime.now():%Y-%m-%d %H:%M:%S} {mins:.1f} min\n")
                say(f"{name}: finished in {mins:.1f} min")
            else:
                (PIPE / f"night_{name}.failed").write_text(f"{datetime.now():%Y-%m-%d %H:%M:%S} {mins:.1f} min\n")
                say(f"{name}: FAILED after {mins:.1f} min (see results/pipeline/night_{name}.log); continuing")
        say("all steps handled; writing the morning report")
        subprocess.run([sys.executable, "scripts/morning_report.py"], cwd=ROOT, env=env)
        # keep the laptop awake for the downloads until they finish or the deadline passes, then restore power
        while not DL_DONE.exists() and datetime.now() < deadline:
            status("compute finished; waiting for downloads before restoring power settings")
            time.sleep(300)
        subprocess.run([sys.executable, "scripts/morning_report.py"], cwd=ROOT, env=env)
        subprocess.run([sys.executable, "scripts/night_power.py", "restore"], cwd=ROOT, env=env)
        (PIPE / "NIGHT_DONE").write_text(f"{datetime.now():%Y-%m-%d %H:%M:%S}\n")
        status("NIGHT DONE. Open results/morning_report.md")
        say("night finished")
    finally:
        stay_awake(False)
        lock.unlink(missing_ok=True)


if __name__ == "__main__":
    try:
        main()
    except Exception:
        import traceback
        PIPE.mkdir(parents=True, exist_ok=True)
        with open(PIPE / "night_log.txt", "a", encoding="utf-8") as f:
            f.write(traceback.format_exc())
        status("FAILED: crashed (see results/pipeline/night_log.txt)")
        raise
