# Project instructions for Claude

Two-hemisphere (left/right) brain model, simulated with AI, in Python.

## Conventions
- Model code goes in `src/brain_model/`. Left- and right-specific behaviour goes in
  `hemispheres/left.py` and `hemispheres/right.py`; shared behaviour goes in `hemispheres/base.py`.
- Anything that passes information between hemispheres goes in `connectivity/`.
- Tunable numbers belong in `configs/*.yaml`, not hard-coded in Python.
- Command-line entry points go in `scripts/`. Outputs go in `results/` (git-ignored).
- Add or update tests in `tests/` with every change, and run `pytest` before finishing.
- Keep `README.md` and `docs/architecture.md` in sync when the structure changes.

## Requirements
- The owner's requirements live in `docs/requirements.md`. Read it before planning new work,
  and ask about any blank sections that matter for the task.
- `docs/project_requirements.md` combines everything agreed so far (original form + Brain SWAT plan +
  results + status), in an order that maps onto the science fair proposal. Update it when plans change.

## User preferences
- The owner is new to this kind of project: explain choices in plain language.
- Add new instructions from the owner to this file so they carry across sessions.
- This is a science fair project aiming for ISEF level. Keep the science honest: state the model's
  assumptions and always compare against a control (the split brain).
- Visual style for the simulation: black background, and the left and right hemispheres shown as
  two separate 3D models that can each be rotated on their own.
- Make the two hemispheres as realistic as possible: genuinely different models (their own real
  wiring, settings and functions) that share some qualities, never mirror copies of each other.
- Interview the owner with questions before planning bigger work; don't assume.
- Working style: build the whole agreed chunk, then explain it in plain language at the end.

## Clinic + data rules (decided 2026-11-24)
- **Don't change any data.** Never edit, delete, retrain or add to anything in `data/` or
  `results/help_dataset/`, and never overwrite `data/processed/help_model.joblib`. Download no new datasets
  (ATLAS and ADNI were declined for now). New features only write simulation outputs to `results/`.
- **UI text is answer-first.** Show big tiles or a traffic light, then one plain sentence (at most ~25 visible
  words), with everything else behind a collapsed "Details". The owner found the wordy AI panel hard to follow.
- **The Clinic:**
  - one explorer tab per disease (stroke, tumour, Alzheimer's, Parkinson's, ALS, MS, TBI, epilepsy);
  - a simple view plus a "Clinician details" toggle;
  - new diseases come from `configs/diseases/*.yaml` or the in-app Disease Builder.
- **The unique part:** the healthy side actively treats the damaged side.
  - Bridge Builder: personalised paired stimulation that strengthens one callosal fibre.
  - Mirror Drive: closed loop, where healthy-side activity triggers damaged-side stimulation.
  - Help-or-Hinder + Hand-off: excite, calm or leave the healthy side, then wean it off.

## Data files and the chat
- Never ask the owner to attach data files (CSV, .nii, .zip) to the chat: they cause "prompt is too
  long". Files stay on disk; the owner gives the path or says "downloaded", and Claude moves them with
  shell commands and inspects them only through small Python summaries (sizes, shapes, row counts).
  `.claude/settings.json` blocks the Read tool on `data/raw`, `data/processed` and scan/zip files.
- Long runs go through `scripts/run_pipeline.py`, started as a Windows scheduled task by
  `scripts/start_pipeline_task.ps1`, so they don't depend on Claude, VS Code or internet, and resume
  after a shutdown. Progress: `results/pipeline/status.txt`.

## Project facts (decided 2026-11-21)
- Timeline: finish within 2-3 days of 2026-11-21. Laptop, no GPU.
- Real data: HCP group data from the ENIGMA Toolbox (`scripts/fetch_enigma_data.py`), plus
  resting fMRI of 2 pilot subjects used only to check/fit the model.
- The GitHub repo is public: never commit HCP data, derived data, or subject IDs (refer to
  "subject A/B"). Work on branch `real-hcp-brain`, small commits, push periodically, PR into main.

## Project direction (decided 2026-11-22): "Brain SWAT"
- The goal is to find the gap in research and industry, and to show in the model a faster, PERSONALISED way for
  the healthy hemisphere to help the damaged one recover.
- The pipeline, for any patient:
  1. DETECT: early warning from left-right signals, including tests that need no scan.
  2. IDENTIFY: the damage, mapped to the 180 Glasser areas per side.
  3. CONTAIN: stop the spread.
  4. RECRUIT: which healthy-side areas to stimulate.
  5. DOSE: which repetition-free practice (imagery, BCI, sleep replay, VNS) and how much.
  6. TIME: the golden period.
  7. PREDICT: physical reps, weeks and final function.
- Both halves matter equally: the prediction (where to stimulate) and the model demonstration.
- Expose many adjustable factors (`configs/care.yaml`, documented in `docs/factors.md`).
- Every number needs an authentic, cited source.
- Patient biomarkers and genes personalise the factors.
- Real lesions come from ATLAS. The owner signs the data-use agreement and downloads the files; never commit them.
- The approved phased plan is kept in Claude's plan file. Work phase by phase, commit, then explain in plain language.
- 2026-11-23: POC first. The AI Help Predictor (trained on simulated patients, tested on held-out areas) and the
  live explorer (click any area -> AI chance + helpers + why; simulate AI plan vs standard care vs split; Beat the AI)
  are built. Next: live EEG BCI (OpenBCI Ganglion recommended; the owner's NeuroSky is single-channel and unsuitable),
  then the Brain SWAT phases (detect, contain, validation against trials, ATLAS, biomarkers, poster).

## Brain SWAT v2 decisions (2026-12-21)
- **Research Notebook** (Claude Doc): https://claude.ai/artifact/HZGAJ8BnLs6AYkWbontWdM. Whenever a new topic, decision
  or result comes up, add it to the right section, plus a dated row in "Results log" or "Ideas and questions".
  docs/project_requirements.md stays the formal requirements.
- Thesis narrowed: the other hemisphere helps SOME diseases/areas/patients; the model predicts when, where, how much.
- Three INDEPENDENT problems: REPAIR, DETECT, CONTAIN. Diseases are sorted into 5 groups (table in the Notebook).
  CONTAIN uses the other side ("firewall") even when a disease cannot be detected early.
- Data: open datasets with no access request may be downloaded into `external/` (git-ignored, never edited/committed):
  ARC ds004884, ds004504, Siena, IXI, ENIGMA summary stats, MNE fsaverage. ATLAS/TUH deferred.
  New separate AI models may be trained (saved in results/models/); help_model.joblib and results/help_dataset/ stay frozen.
- Real models (M1 lesion, M1b outcome, M2 EEG health, M3 EEG warning) feed the left/right 360-area simulation;
  M4 recovery/risk trains on simulated patients.
- Overnight runs: `scripts/run_night.py` (queue in results/pipeline/queue_night0.json, deadline guard, never cuts a
  running step), `scripts/fetch_open_data.py`, `scripts/night_power.py`, started by `scripts/start_night_tasks.ps1`.
  Morning summary: results/morning_report.md.
