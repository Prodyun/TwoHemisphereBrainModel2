"""M2: an EEG brain-health model trained on REAL resting EEG (OpenNeuro ds004504, Miltiadous 2023).

    python scripts/train_eeg_health_model.py

Data: external/ds004504 (88 people: A = Alzheimer's 36, F = frontotemporal dementia 23, C = healthy 29; MMSE score),
the dataset's own preprocessed eyes-closed recordings (derivatives/). Read only.

Features per person (electrode level, 19 channels, Welch spectra):
  - relative band power: delta 1-4, theta 4-8, alpha 8-13, beta 13-30 Hz, per region (frontal, central,
    temporal, parietal, occipital) and per side
  - theta/alpha ratio, peak alpha frequency
  - LEFT-RIGHT asymmetry (L-R)/(L+R) for 8 mirror electrode pairs per band, and its mean absolute size
Tests (every score is out-of-fold: each person is predicted by a model that never saw them):
  1. dementia (A or F) vs healthy: AUC with a bootstrap 95% CI, against a shuffled-label control
  2. three groups (A / F / C): balanced accuracy
  3. MMSE (memory test score) from EEG: R^2
  4. brain-health score 0-100 = 100 x P(healthy), and its correlation with MMSE
Writes results/models/eeg_health/report.md, model.joblib (fitted on everyone), and caches features in
results/features/ds004504.csv. The source-level version (EEG traced to the 360 Glasser areas) is a later step.
"""
import json
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
os.chdir(ROOT)
DS = ROOT / "external" / "ds004504"
OUT = ROOT / "results" / "models" / "eeg_health"
FEAT = ROOT / "results" / "features" / "ds004504.csv"

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

BANDS = {"delta": (1, 4), "theta": (4, 8), "alpha": (8, 13), "beta": (13, 30)}
REGIONS = {"frontal": ["Fp1", "Fp2", "F3", "F4", "F7", "F8", "Fz"], "central": ["C3", "C4", "Cz"],
           "temporal": ["T3", "T4", "T5", "T6"], "parietal": ["P3", "P4", "Pz"], "occipital": ["O1", "O2"]}
PAIRS = [("Fp1", "Fp2"), ("F3", "F4"), ("F7", "F8"), ("C3", "C4"), ("T3", "T4"), ("P3", "P4"), ("T5", "T6"), ("O1", "O2")]
LEFT = {a for a, _ in PAIRS}
RIGHT = {b for _, b in PAIRS}


def wait_for_download(max_min: int = 90) -> None:
    st = ROOT / "results" / "downloads" / "status.json"
    t0 = time.time()
    while time.time() - t0 < max_min * 60:
        if st.exists() and json.loads(st.read_text()).get("ds004504", {}).get("state") == "complete":
            return
        print("waiting for the ds004504 download to finish ...", flush=True)
        time.sleep(120)


def features(path: Path) -> dict:
    import mne
    from scipy.signal import welch
    raw = mne.io.read_raw_eeglab(path, preload=True, verbose=False)
    sf = raw.info["sfreq"]
    x = raw.get_data()
    f, p = welch(x, fs=sf, nperseg=int(4 * sf), noverlap=int(2 * sf), axis=-1)
    keep = (f >= 1) & (f <= 30)
    total = p[:, keep].sum(axis=1)
    ch = raw.ch_names
    bp = {b: p[:, (f >= lo) & (f < hi)].sum(axis=1) / total for b, (lo, hi) in BANDS.items()}
    out = {}
    for b, v in bp.items():
        for reg, names in REGIONS.items():
            idx = [ch.index(n) for n in names if n in ch]
            out[f"{b}_{reg}"] = float(v[idx].mean())
        for side, names in (("left", LEFT), ("right", RIGHT)):
            idx = [ch.index(n) for n in names if n in ch]
            out[f"{b}_{side}"] = float(v[idx].mean())
        asym = []
        for a, c in PAIRS:
            if a in ch and c in ch:
                la, rc = p[ch.index(a), (f >= BANDS[b][0]) & (f < BANDS[b][1])].sum(), \
                    p[ch.index(c), (f >= BANDS[b][0]) & (f < BANDS[b][1])].sum()
                val = (la - rc) / (la + rc)
                out[f"asym_{b}_{a}{c}"] = float(val)
                asym.append(abs(val))
        out[f"asym_{b}_mean_abs"] = float(np.mean(asym))
    out["theta_alpha_ratio"] = float(bp["theta"].mean() / bp["alpha"].mean())
    am = (f >= 6) & (f <= 13)
    occ = [ch.index(n) for n in ("O1", "O2", "P3", "P4", "Pz") if n in ch]
    out["peak_alpha_hz"] = float(f[am][np.argmax(p[np.ix_(occ, np.nonzero(am)[0])].mean(axis=0))])
    return out


def build_table() -> pd.DataFrame:
    parts = pd.read_csv(DS / "participants.tsv", sep="\t")
    cached = pd.read_csv(FEAT) if FEAT.exists() else pd.DataFrame()
    rows = cached.to_dict("records") if len(cached) else []
    have = {r["participant_id"] for r in rows}
    for _, r in parts.iterrows():
        if r["participant_id"] in have:
            continue
        files = sorted((DS / "derivatives" / r["participant_id"] / "eeg").glob("*_eeg.set"))
        if not files:
            print("missing", r["participant_id"])
            continue
        try:
            rows.append({"participant_id": r["participant_id"], **features(files[0])})
            print("features", r["participant_id"], flush=True)
        except Exception as e:
            print("skip", r["participant_id"], e)
    df = pd.DataFrame(rows)
    FEAT.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(FEAT, index=False)
    return parts.merge(df, on="participant_id")


def boot_auc(y, s, n=2000, seed=0):
    from sklearn.metrics import roc_auc_score
    rng = np.random.default_rng(seed)
    vals = []
    for _ in range(n):
        i = rng.integers(0, len(y), len(y))
        if len(set(y[i])) == 2:
            vals.append(roc_auc_score(y[i], s[i]))
    return float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))


def main() -> int:
    from scipy.stats import spearmanr
    from sklearn.ensemble import GradientBoostingRegressor
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import balanced_accuracy_score, r2_score, roc_auc_score
    from sklearn.model_selection import RepeatedStratifiedKFold, StratifiedKFold, cross_val_predict
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    import joblib

    wait_for_download()
    df = build_table()
    feats = [c for c in df.columns if c not in ("participant_id", "Gender", "Age", "Group", "MMSE")]
    X = df[feats].to_numpy(float)
    groups = df["Group"].to_numpy()
    y = (groups != "C").astype(int)  # 1 = dementia
    n = len(df)
    clf = make_pipeline(StandardScaler(), LogisticRegression(C=0.3, max_iter=5000))

    # 1. dementia vs healthy, out-of-fold, averaged over 10 repeats of 5-fold
    rs = RepeatedStratifiedKFold(n_splits=5, n_repeats=10, random_state=0)
    oof = np.zeros(n)
    counts = np.zeros(n)
    for tr, te in rs.split(X, y):
        m = clf.fit(X[tr], y[tr])
        oof[te] += m.predict_proba(X[te])[:, 1]
        counts[te] += 1
    oof /= counts
    auc = roc_auc_score(y, oof)
    lo, hi = boot_auc(y, oof)
    rng = np.random.default_rng(1)
    skf = StratifiedKFold(5, shuffle=True, random_state=0)
    null = []
    for _ in range(50):
        yp = rng.permutation(y)
        null.append(roc_auc_score(yp, cross_val_predict(clf, X, yp, cv=skf, method="predict_proba")[:, 1]))
    p_perm = float((np.sum(np.array(null) >= auc) + 1) / (len(null) + 1))

    # 2. three groups
    clf3 = make_pipeline(StandardScaler(), LogisticRegression(C=0.3, max_iter=5000))
    pred3 = cross_val_predict(clf3, X, groups, cv=StratifiedKFold(5, shuffle=True, random_state=0))
    bacc = balanced_accuracy_score(groups, pred3)

    # 3. MMSE from EEG
    ok = df["MMSE"].notna().to_numpy()
    reg = GradientBoostingRegressor(random_state=0, max_depth=2, n_estimators=200, learning_rate=0.05)
    mm = cross_val_predict(reg, X[ok], df["MMSE"].to_numpy(float)[ok],
                           cv=StratifiedKFold(5, shuffle=True, random_state=0).split(X[ok], groups[ok]))
    r2 = r2_score(df["MMSE"].to_numpy(float)[ok], mm)

    # 4. brain-health score
    health = 100 * (1 - oof)
    rho, p_rho = spearmanr(health[ok], df["MMSE"].to_numpy(float)[ok])

    # asymmetry by group (two-hemisphere angle)
    asym = df.groupby("Group")[[c for c in feats if c.endswith("_mean_abs")]].mean().round(3)

    OUT.mkdir(parents=True, exist_ok=True)
    final = clf.fit(X, y)
    joblib.dump({"model": final, "features": feats, "trained_on": "ds004504 (88 people)",
                 "target": "P(dementia); brain health = 100 x (1 - P)"}, OUT / "model.joblib")
    names = {"A": "Alzheimer's", "F": "FTD", "C": "healthy"}
    per_group = pd.Series(health).groupby(groups).agg(["mean", "std"]).round(1)
    lines = [
        "# M2 EEG brain-health model (real EEG, OpenNeuro ds004504)", "",
        f"{n} people, electrode-level features ({len(feats)}). Every score is out-of-fold. Model results on a small dataset.", "",
        "| Test | Result | Control |", "|---|---|---|",
        f"| Dementia vs healthy: AUC | {auc:.3f} (95% CI {lo:.3f} to {hi:.3f}) | shuffled labels (50 shuffles): {np.mean(null):.3f}, p = {p_perm:.3f} (smallest possible 0.020) |",
        f"| Three groups (AD / FTD / healthy): balanced accuracy | {bacc:.3f} | chance = 0.333 |",
        f"| MMSE from EEG: R² | {r2:.3f} | 0 = no better than the average |",
        f"| Brain-health score vs MMSE: Spearman ρ | {rho:.3f} (p = {p_rho:.2g}) | |",
        "", "## Brain-health score by group (0-100, out-of-fold)", "", "| Group | Mean | SD |", "|---|---|---|"]
    lines += [f"| {names.get(g, g)} | {r['mean']} | {r['std']} |" for g, r in per_group.iterrows()]
    lines += ["", "## Left-right asymmetry by group (mean |L-R|/(L+R) over 8 mirror electrode pairs)", "",
              "| Group | " + " | ".join(c.replace("asym_", "").replace("_mean_abs", "") for c in asym.columns) + " |",
              "|---|" + "---|" * len(asym.columns)]
    lines += [f"| {names.get(g, g)} | " + " | ".join(str(v) for v in r.values) + " |" for g, r in asym.iterrows()]
    lines += ["", "Limits: 88 people from one site; electrode level only (not yet traced to the 360 areas);",
              "brain-health score is P(healthy) from this model, not a clinical measure."]
    (OUT / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("wrote", OUT / "report.md")
    return 0


if __name__ == "__main__":
    sys.exit(main())
