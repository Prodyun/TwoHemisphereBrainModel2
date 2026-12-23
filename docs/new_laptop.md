# Running Brain SWAT on another laptop

GitHub holds the **code, settings, tests and docs**. It never holds **data**, for three reasons:

1. **HCP terms:** the Human Connectome Project's terms allow you to use the data, but not to share it again.
   The repo is public, so HCP files, files made from them, and subject IDs must never go into it.
2. **Size:** GitHub refuses files over 100 MB. The data is about 38 GB in total.
3. **Already online:** most of the data is open and can be downloaded again by script.

## 1. Code + small data (about 10 minutes)
You need Windows, Python 3.11 or newer, and Git.

```powershell
git clone https://github.com/Prodyun/TwoHemisphereBrainModel2.git
cd TwoHemisphereBrainModel2
git checkout real-hcp-brain
powershell -ExecutionPolicy Bypass -File scripts\setup_new_laptop.ps1
```

The script installs the Python packages, then downloads and rebuilds:
- the HCP group brain (ENIGMA Toolbox);
- the Glasser atlas;
- the gene and receptor maps.

Then it runs a quick test. After that, `python scripts/explore.py` works.

## 2. Open datasets (about 34 GB; optional; resumable)
```powershell
powershell -ExecutionPolicy Bypass -File scripts\setup_new_laptop.ps1 -OpenData
```
This downloads the following into `external/`:

| Dataset | Content |
|---|---|
| ARC | stroke scans |
| ds004504 | dementia EEG |
| Siena | epilepsy EEG |
| IXI | healthy scans |
| ENIGMA | epilepsy maps |
| fsaverage | brain template |

It needs no login, and resumes if it is interrupted. These datasets are needed only to retrain the real-data models.

## 3. HCP pilot fMRI (only the owner; optional)
This is needed only for the "real vs model" fMRI check.
1. Log in to BALSA with your own HCP account.
2. Download the HCP-YA "Rest3TRecommended" files for the two pilot subjects into `data/raw/hcp/<subject>/`.
3. Write their two IDs, one per line, in `data/raw/pilot_subjects.txt`. This file stays off GitHub.
4. Re-run the setup script. It builds `data/processed/subject_fc.npz`.

## 4. Results and trained AI models (copy them privately, not through GitHub)
`results/` and `data/processed/help_model.joblib` (about 150 MB) took several nights to compute. Copy them by
**USB drive or your own private OneDrive/Google Drive**:
- `results/`, the whole folder, including `results/help_dataset/` and `results/models/`;
- `data/processed/help_model.joblib`.

Put them in the same places on the new laptop.

If you can't copy them, they can be recomputed: `scripts/run_night.py` re-runs the overnight queue (about 1–2 nights).
Without `help_model.joblib`, the explorer still runs, but without the "AI chance" tiles.
