"""Download the open datasets (no access request needed) into external/, resumably.

    python scripts/fetch_open_data.py                 # all, smallest first
    python scripts/fetch_open_data.py --only enigma_epilepsy ds004504

Datasets (each used to train or check a model; never edited, never committed; external/ is git-ignored):
  enigma_epilepsy  ENIGMA Toolbox summary statistics: epilepsy (left/right TLE), Parkinson's, asymmetry  tiny
  fsaverage        MNE fsaverage template + HCP-MMP1 (Glasser) labels for it, for EEG -> areas  ~0.3 GB
  ds004504         OpenNeuro: resting EEG, Alzheimer's / FTD / healthy (Miltiadous 2023)   a few GB, CC0
  ixi_t1           IXI: ~580 healthy T1 MRI scans + demographics (brain-development.org)    ~4.5 GB, CC BY-SA 3.0
  siena            PhysioNet Siena Scalp EEG: 14 focal-epilepsy patients                    ~20 GB, CC BY 4.0
  arc              OpenNeuro ds004884 Aphasia Recovery Cohort: lesion masks, T1w + T2w, participants (WAB)
                   only those files (the full dataset is ~293 GB)                           ~tens of GB, CC0

Every file is checked by size (and by SHA-256 where the source lists it) and skipped if already complete; a
partial file is continued with an HTTP Range request. Progress: results/downloads/status.json (+ log.txt).
When all datasets have been tried it writes results/downloads/DONE.
"""
import argparse
import ctypes
import hashlib
import json
import os
import re
import sys
import time
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
EXT = ROOT / "external"
OUT = ROOT / "results" / "downloads"
UA = {"User-Agent": "research-downloader/1.0"}
S3 = "https://s3.amazonaws.com/openneuro.org"


def stay_awake(on: bool) -> None:
    if os.name == "nt":
        ctypes.windll.kernel32.SetThreadExecutionState(0x80000000 | (0x00000001 if on else 0))


def log(msg: str) -> None:
    line = f"[{datetime.now():%Y-%m-%d %H:%M:%S}] {msg}"
    print(line, flush=True)
    with open(OUT / "log.txt", "a", encoding="utf-8") as f:
        f.write(line + "\n")


def set_status(name: str, **kw) -> None:
    p = OUT / "status.json"
    d = json.loads(p.read_text(encoding="utf-8")) if p.exists() else {}
    d.setdefault(name, {}).update(kw, updated=f"{datetime.now():%H:%M}")
    p.write_text(json.dumps(d, indent=1), encoding="utf-8")


def fetch(url: str, dest: Path, size: int | None = None, sha256: str | None = None, tries: int = 6) -> int:
    """Download url -> dest, resuming a partial file. Returns bytes on disk."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and size is not None and dest.stat().st_size == size:
        return size
    for attempt in range(tries):
        try:
            have = dest.stat().st_size if dest.exists() else 0
            if size is not None and have > size:
                dest.unlink()
                have = 0
            req = urllib.request.Request(url, headers=dict(UA, **({"Range": f"bytes={have}-"} if have else {})))
            with urllib.request.urlopen(req, timeout=60) as r:
                mode = "ab" if have and r.status == 206 else "wb"
                with open(dest, mode) as f:
                    while chunk := r.read(1 << 20):
                        f.write(chunk)
            got = dest.stat().st_size
            if size is not None and got != size:
                raise IOError(f"size {got} != {size}")
            if sha256:
                h = hashlib.sha256()
                with open(dest, "rb") as f:
                    for b in iter(lambda: f.read(1 << 20), b""):
                        h.update(b)
                if h.hexdigest() != sha256:
                    dest.unlink()
                    raise IOError("checksum mismatch; downloading again")
            return got
        except Exception as e:  # network hiccup: wait and continue from where it stopped
            wait = min(300, 15 * 2 ** attempt)
            log(f"  retry {attempt + 1}/{tries} for {dest.name} in {wait}s ({e})")
            time.sleep(wait)
    raise IOError(f"gave up on {url}")


def download_list(name: str, items: list[tuple[str, Path, int | None, str | None]]) -> None:
    total = sum(s or 0 for _, _, s, _ in items)
    done_b, n_ok, failed = 0, 0, []
    set_status(name, state="downloading", files=f"0/{len(items)}", gb=f"0/{total / 1e9:.1f}")
    for i, (url, dest, size, sha) in enumerate(items, 1):
        try:
            done_b += fetch(url, dest, size, sha)
            n_ok += 1
        except Exception as e:
            failed.append(dest.name)
            log(f"  FAILED {dest.name}: {e}")
        if i % 20 == 0 or i == len(items):
            set_status(name, files=f"{n_ok}/{len(items)}", gb=f"{done_b / 1e9:.1f}/{total / 1e9:.1f}")
    set_status(name, state="complete" if not failed else "incomplete",
               note=f"{len(failed)} files failed (re-run to retry)" if failed else "")


def s3_list(prefix: str) -> list[tuple[str, int]]:
    """All (key, size) under an OpenNeuro S3 prefix (public bucket)."""
    out, token = [], None
    while True:
        q = {"list-type": "2", "prefix": prefix}
        if token:
            q["continuation-token"] = token
        with urllib.request.urlopen(urllib.request.Request(f"{S3}?{urllib.parse.urlencode(q)}", headers=UA),
                                    timeout=60) as r:
            root = ET.fromstring(r.read())
        ns = {"s": root.tag.split("}")[0].strip("{")}
        for c in root.findall("s:Contents", ns):
            out.append((c.find("s:Key", ns).text, int(c.find("s:Size", ns).text)))
        if root.findtext("s:IsTruncated", namespaces=ns) == "true":
            token = root.findtext("s:NextContinuationToken", namespaces=ns)
        else:
            return out


def openneuro(name: str, ds: str, keep=lambda key: True) -> None:
    log(f"{name}: listing {ds}")
    keys = [(k, s) for k, s in s3_list(f"{ds}/") if keep(k) and not k.endswith("/")]
    items = [(f"{S3}/{urllib.parse.quote(k)}", EXT / name / k[len(ds) + 1:], s, None) for k, s in keys]
    log(f"{name}: {len(items)} files, {sum(s for _, s in keys) / 1e9:.1f} GB")
    download_list(name, items)


def get_enigma() -> None:
    api = "https://api.github.com/repos/MICA-MNI/ENIGMA/contents/enigmatoolbox/datasets/summary_statistics"
    with urllib.request.urlopen(urllib.request.Request(api, headers=UA), timeout=60) as r:
        files = json.loads(r.read())
    items = [(f["download_url"], EXT / "enigma_epilepsy" / f["name"], f["size"], None)
             for f in files if f["name"].lower().startswith(("allepi", "allotherepi", "gge", "tlemts", "parkinsons", "asymm_"))]
    download_list("enigma_epilepsy", items)


def get_fsaverage() -> None:
    import mne
    subjects = EXT / "mne_subjects"
    subjects.mkdir(parents=True, exist_ok=True)
    set_status("fsaverage", state="downloading")
    mne.datasets.fetch_fsaverage(subjects_dir=subjects, verbose=False)
    mne.datasets.fetch_hcp_mmp_parcellation(subjects_dir=subjects, accept=True, verbose=False)
    n = sum(1 for _ in subjects.rglob("*") if _.is_file())
    set_status("fsaverage", state="complete", files=n,
               gb=f"{sum(p.stat().st_size for p in subjects.rglob('*') if p.is_file()) / 1e9:.2f}")


def get_ixi() -> None:
    base = "https://biomedic.doc.ic.ac.uk/brain-development/downloads/IXI/"
    items = []
    for fn in ("IXI-T1.tar", "IXI.xls"):
        req = urllib.request.Request(base + fn, headers=UA, method="HEAD")
        with urllib.request.urlopen(req, timeout=60) as r:
            items.append((base + fn, EXT / "ixi" / fn, int(r.headers.get("Content-Length", 0)) or None, None))
    download_list("ixi_t1", items)


def get_siena() -> None:
    base = "https://physionet.org/files/siena-scalp-eeg/1.0.0/"
    with urllib.request.urlopen(urllib.request.Request(base + "SHA256SUMS.txt", headers=UA), timeout=60) as r:
        lines = r.read().decode().splitlines()
    items = []
    for ln in lines:
        m = re.match(r"([0-9a-f]{64})\s+\*?(.+)", ln.strip())
        if m:
            sha, rel = m.groups()
            items.append((base + urllib.parse.quote(rel), EXT / "siena" / rel, None, sha))
    download_list("siena", items)


def arc_keep(key: str) -> bool:
    rel = key.split("/", 1)[1]
    if rel.startswith("derivatives/lesion_masks/"):
        return True
    if "/" not in rel:  # participants.tsv, dataset_description.json, README ...
        return True
    return bool(re.search(r"/anat/.*_(T1w|T2w)\.(nii\.gz|json)$", rel))


DATASETS = {
    "enigma_epilepsy": get_enigma,
    "fsaverage": get_fsaverage,
    "ds004504": lambda: openneuro("ds004504", "ds004504"),
    "ixi_t1": get_ixi,
    "siena": get_siena,
    "arc": lambda: openneuro("arc", "ds004884", arc_keep),
}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", nargs="+", choices=list(DATASETS))
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    EXT.mkdir(parents=True, exist_ok=True)
    if (OUT / "DONE").exists() and not args.only:
        print("Downloads already finished (results/downloads/DONE).")
        return
    lock = OUT / "running.lock"
    if lock.exists():
        pid = lock.read_text().strip()
        if pid.isdigit():
            sys.path.insert(0, str(Path(__file__).resolve().parent))
            from run_pipeline import _alive
            if _alive(int(pid)):
                print(f"Already running (process {pid}).")
                return
    lock.write_text(str(os.getpid()))
    stay_awake(True)
    try:
        for name in args.only or DATASETS:
            st = json.loads((OUT / "status.json").read_text()) if (OUT / "status.json").exists() else {}
            if st.get(name, {}).get("state") == "complete":
                log(f"{name}: already complete")
                continue
            log(f"{name}: start")
            try:
                DATASETS[name]()
                log(f"{name}: finished")
            except Exception as e:
                set_status(name, state="failed", note=str(e)[:200])
                log(f"{name}: FAILED ({e}); moving on")
        st = json.loads((OUT / "status.json").read_text()) if (OUT / "status.json").exists() else {}
        if not args.only and all(st.get(n, {}).get("state") == "complete" for n in DATASETS):
            (OUT / "DONE").write_text(f"{datetime.now():%Y-%m-%d %H:%M:%S}\n")
    finally:
        stay_awake(False)
        lock.unlink(missing_ok=True)


if __name__ == "__main__":
    try:
        main()
    except Exception:
        import traceback
        OUT.mkdir(parents=True, exist_ok=True)
        with open(OUT / "log.txt", "a", encoding="utf-8") as f:
            f.write(traceback.format_exc())
        raise
