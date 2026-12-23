"""Night power settings for unattended runs (plugged-in / AC values only; battery settings are never touched).

    python scripts/night_power.py apply     # save the current AC values, then: never sleep, never hibernate,
                                            # lid close = do nothing, wake timers allowed
    python scripts/night_power.py restore   # put the saved values back (safe to call twice)
    python scripts/night_power.py show

Saved values: results/pipeline/power_backup.json
"""
import json
import re
import subprocess
import sys
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BACKUP = ROOT / "results" / "pipeline" / "power_backup.json"
# (subgroup, setting) -> night value. Aliases understood by powercfg.
SETTINGS = {
    ("SUB_SLEEP", "STANDBYIDLE"): 0,   # sleep after: never
    ("SUB_SLEEP", "HIBERNATEIDLE"): 0,  # hibernate after: never
    ("SUB_BUTTONS", "LIDACTION"): 0,    # closing the lid: do nothing
    ("SUB_SLEEP", "RTCWAKE"): 1,        # allow wake timers (safety net for the scheduled tasks)
    ("SUB_VIDEO", "VIDEOIDLE"): 0,      # screen never turns off: on Modern Standby laptops screen-off = sleep
}


def current_ac(sub: str, setting: str) -> int | None:
    out = subprocess.run(["powercfg", "/query", "SCHEME_CURRENT", sub, setting], capture_output=True, text=True).stdout
    m = re.search(r"Current AC Power Setting Index:\s*0x([0-9a-fA-F]+)", out)
    return int(m.group(1), 16) if m else None


def set_ac(sub: str, setting: str, value: int) -> bool:
    r = subprocess.run(["powercfg", "/setacvalueindex", "SCHEME_CURRENT", sub, setting, str(value)],
                       capture_output=True, text=True)
    return r.returncode == 0


def activate() -> None:
    subprocess.run(["powercfg", "/setactive", "SCHEME_CURRENT"], capture_output=True)


def main() -> None:
    cmd = sys.argv[1] if len(sys.argv) > 1 else "show"
    BACKUP.parent.mkdir(parents=True, exist_ok=True)
    if cmd == "show":
        for (sub, s) in SETTINGS:
            print(sub, s, current_ac(sub, s))
    elif cmd == "apply":
        if not BACKUP.exists():  # never overwrite the original values with night values
            saved = {f"{sub}/{s}": current_ac(sub, s) for (sub, s) in SETTINGS}
            BACKUP.write_text(json.dumps({"saved_at": datetime.now().isoformat(timespec="seconds"),
                                          "ac": saved, "restored": False}, indent=1))
        failed = [f"{sub}/{s}" for (sub, s), v in SETTINGS.items() if not set_ac(sub, s, v)]
        activate()
        for (sub, s) in SETTINGS:
            print(sub, s, "->", current_ac(sub, s))
        if failed:
            print("COULD NOT SET:", ", ".join(failed))
            sys.exit(1)
    elif cmd == "restore":
        if not BACKUP.exists():
            print("nothing saved")
            return
        b = json.loads(BACKUP.read_text())
        for key, v in b["ac"].items():
            if v is not None:
                sub, s = key.split("/")
                set_ac(sub, s, v)
        activate()
        b["restored"] = datetime.now().isoformat(timespec="seconds")
        BACKUP.write_text(json.dumps(b, indent=1))
        print("restored", b["ac"])


if __name__ == "__main__":
    main()
