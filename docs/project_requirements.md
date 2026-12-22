# Two-Hemisphere Brain Model → "Brain SWAT"
## Complete Project Requirements (source for the science fair proposal)

*Combined on 2026-11-22. It brings together everything agreed from the start of the project:
the original requirements form (`docs/requirements.md`), the project instructions (`CLAUDE.md`),
the click-any-area plan, the Brain SWAT plan, the architecture and data docs, and the finished results.*

**How to read the status labels**
- ✅ **Done**: built, tested and with results
- 🔧 **In progress**: code started, not finished
- 📋 **Planned**: agreed but not started

Every requirement has an ID (for example R-EXP-3), so the proposal can point to it.

---

## Part A: The proposal core

### A1. Project title (working)
**"Brain SWAT: a personalized model of how the healthy hemisphere helps the damaged one, from early
detection to recovery"**

### A2. Category
Computational biology / neuroscience (ISEF category to be confirmed with the fair: likely
*Computational Biology and Bioinformatics* or *Neuroscience*). Aim: ISEF international level.

### A3. Rationale (the problem and the gap)
The brain has two hemispheres. They are distinct, but they share some qualities, and they are linked by the
corpus callosum. When one hemisphere is damaged (by stroke, tumor or a spreading disease), the healthy
hemisphere can send signals across. The aim is for it to collaborate with the damaged side, not override it.
Recovery normally needs very large numbers of physical repetitions.

Gaps found in our 2023–2026 literature review (each number must be re-checked against the primary paper; see Part E):
- **Healthy-side stimulation is one-size-fits-all, and the large trials were negative:**
  - NICHE (n = 199), E-FIT and TRANSPORT2 (Lancet Neurology 2025) were all negative.
  - Only 2 of 70 rTMS studies boosted the healthy side.
  - There is no validated rule for choosing the target for each patient.
- **Personalized connectivity-based targeting works in depression** (SAINT: 78.6% vs 13.3% remission).
  For stroke it has only been simulated, never validated.
- **Repetition-free therapies give only modest gains:**
  - motor imagery plus action observation: SMD 0.58–1.02
  - BCI-FES: SMD 0.50
  - mirror therapy: SMD 0.47
  - VNS: about 2×, but still more than 300 physical repetitions per session
  - sleep replay: pilot studies only
- **The FDA-authorized IpsiHand BCI uses the healthy hemisphere's signals**, which supports our premise.
- **Containment:**
  - No study simulates which brain areas to protect to stop spread along the connectome.
  - Anti-tau antibodies (bepranemab) slowed spread on PET but helped only early, low-tau patients.
  - Stroke neuroprotection (nerinetide) seems to work only within about 3 h.
  - Both results are timing effects.
- **Golden period:**
  - CPASS: extra therapy at 2–3 months gave +6.87 ARAT, at 30 days or earlier +5.25, at 6 months or later +2.41 (not significant).
  - How fast this window closes has never been measured in humans.
- **No one combines** detect → identify → contain → personalized healthy-side target → dose → timing in
  one patient model. That combination is this project's contribution.

### A4. Research questions
1. **(Done)** Can the healthy hemisphere, through the corpus callosum, help a damaged hemisphere keep working,
   compared with a split brain (callosum cut)?
2. **(Done)** Is that help the same in both directions, and for every ability and every starting area?
3. **(Planned)** For a given patient, *which* healthy-side areas should be stimulated, how strongly, with which
   method and when, so that recovery is fastest?
4. **(Planned)** Can left-right signals reveal hidden damage *before* function drops (early detection),
   including through cheap channels that need no scan?
5. **(Planned)** Which small set of "gatekeeper" areas, if protected, stops a spreading disease most?

### A5. Hypotheses
| ID | Hypothesis | Status |
|---|---|---|
| H1 | A connected brain keeps more function in the damaged hemisphere than a split brain | ✅ Supported in the model (see A7) |
| H2 | The help differs by side and by ability, because the two hemispheres have different wiring and jobs | ✅ Supported (left damaged gets more help than right; vision can be hurt) |
| H3 | A personalized healthy-side target beats the standard target (healthy M1, mirror area, right IFG 45) | 📋 To test |
| H4 | Left-right markers (homotopic FC, callosal traffic, symmetry index) leave the healthy range before function drops below 90% | 📋 To test |
| H5 | Repetition-free methods (imagery, BCI, sleep replay, VNS), given at the right time, reduce the physical repetitions needed to reach 80% function | 📋 To test |
| H6 | Protecting a few gatekeeper areas stops more spread than protecting hubs or random areas | 📋 To test |

### A6. Engineering goal
Build **Brain SWAT**, a pipeline that takes a patient's data and produces a **personal response plan**:

| Step | What it does |
|---|---|
| **DETECT** | early warning from left-right signals |
| **IDENTIFY** | what the problem is and where |
| **CONTAIN** | a "cordon" of gatekeeper areas |
| **RECRUIT** | the healthy-side areas to stimulate |
| **DOSE** | how much help, and which repetition-free method |
| **TIME** | the golden period |
| **PREDICT** | recovery curves and three headline measures |

### A7. Results so far (model results, not clinical proof)

> **Calibration update (2026-11-27, `docs/calibration.md`).** The healing settings are now fitted to the
> van der Vliet 2020 recovery curves and CPASS. The batch numbers below were made with the old, guessed (slower)
> healing. With the calibrated healing, the connected brain still has less leftover damage than the split brain
> in every one of 12 test strokes, but the function gain falls to about +0.8 points (from +6.5). The reason:
> mild-to-moderate strokes now mostly heal on their own. CPASS's size is not matched yet. Re-run the batch before the poster.
In the main batch, each run lasted 20 seeds and used 20 start areas. *Help* means function kept in the damaged
hemisphere, connected brain minus split brain, in percentage points.

| Experiment | Mean help | 95% CI |
|---|---|---|
| Left disorder, real callosum (main) | +8.5 | +6.8 to +10.1 |
| Right disorder | +3.4 | +2.4 to +4.5 |
| Stroke instead of spreading | +1.0 | +0.8 to +1.2 |
| No plasticity | +8.9 | +7.0 to +10.7 |
| Mirror-only callosum | +20.0 | +17.7 to +22.4 |
| Real + mirror callosum | +17.7 | +16.1 to +19.4 |

- **Headline run** (start at Broca's area, L_44): 45% of the left hemisphere was damaged.
  Function kept was 91% with the callosum and 80% split, so the callosum added **+11.2 points**.
- **Support map** (all 360 start areas, 3 seeds each):
  - **Left damaged:** the right side helps from all 180 areas (+8.2, CI +7.7 to +8.8).
    Help is largest in the motor and touch areas (4, 1, 6d, 3b) and smallest in the temporal language areas (STS).
  - **Right damaged:** the left helps less (+3.3, CI +3.0 to +3.7). It helps at 159 areas, has no real effect at 21, and hurts overall at none.
- **Interference finding:** when the right hemisphere is damaged, its **vision gets worse** with the
  callosum connected (−3.8 points, at 142 of 180 start areas). The cause is that the left sends its own,
  different half of the visual field. This was not tuned into the model; it is a model result.
- **Plasticity** did not add a significant benefit (difference +0.4, CI −0.3 to +1.1).
- **Check against real brains** (resting-state fMRI):
  - Real wiring matched real activity far better than shuffled wiring (0.256 vs 0.023).
  - Separate left/right settings did **not** fit better than identical ones (0.256 vs 0.257, held out).
  - So the hemispheres differ through their wiring and jobs, not their settings.

---

## Part B: Detailed requirements

### B1. Model: two distinct hemispheres (✅ Done)
| ID | Requirement |
|---|---|
| R-MOD-1 | A brain-region network model: each area is a simplified population of neurons, not spiking neurons. Chosen over neural networks and LLM agents. |
| R-MOD-2 | 180 Glasser HCP-MMP1.0 areas per hemisphere (360 total), built from real HCP group data |
| R-MOD-3 | The two hemispheres are **genuinely different models**: each has its own real wiring, its own settings and its own jobs. They share the same equation and atlas. They are **never mirror copies**. |
| R-MOD-4 | Left jobs: language, math/sequences, and vision and movement for the right side of the body |
| R-MOD-5 | Right jobs: spatial attention, faces, emotion in the voice (prosody), and vision and movement for the left side of the body |
| R-MOD-6 | Each hemisphere also does a weaker copy of the other side's jobs (`shared_task`) |
| R-MOD-7 | Update rule: activity → tanh(health × (neighbour + job input) + callosum input + noise). Damage reduces an area's own processing, but help arriving through the callosum is not reduced. **This is the key assumption.** |
| R-MOD-8 | Function score: how well each hemisphere and each job still follows its input, compared with a healthy run |

### B2. Corpus callosum (✅ Done; 🔧 inhibition in progress)
| ID | Requirement |
|---|---|
| R-CC-1 | Three wiring options: `real` measured fibres, `mirror` (only the matching area), or `both` |
| R-CC-2 | A damaged sender transmits less |
| R-CC-3 | Plasticity: links into damaged areas strengthen, and the healthy side takes over some of the damaged side's jobs ("takeover"). This happens only when the brain is connected. |
| R-CC-4 | `cross_spread`: optionally, the disease can also leak across the callosum, which creates a trade-off between helping and spreading |
| R-CC-5 | ✅ Interhemispheric inhibition (the "brake"), limited to movement areas. Swept against NICHE, Di Pino and DCM patterns (2026-11-27): no value passed all three, so it stays off by default. |

### B3. Disorders (✅ Done; 🔧 tumor and patient maps in progress; 📋 others)
| ID | Requirement |
|---|---|
| R-DIS-1 | Spreading disease: the network Fisher-Kolmogorov model (Weickenmeier 2019; Schafer 2021). It travels as a front along the real wiring. |
| R-DIS-2 | Stroke: sudden damage to the start area and its strongest neighbours, which does not spread |
| R-DIS-3 | The disorder can start at **any of the 360 areas**, on either hemisphere |
| R-DIS-4 | 🔧 Tumor: slow growth plus pressure on neighbours |
| R-DIS-5 | 🔧 A patient's measured damage map (`damage_map`), on one or both hemispheres |
| R-DIS-6 | 📋 Additional types: Alzheimer's-like, PPA, Parkinson's-like (cortex only), ALS-like, MS-like (callosal) |

### B3b. The Clinic (✅ built 2026-11-24)

| ID | Requirement | Status |
|---|---|---|
| R-CL-1 | One explorer tab per disease from `configs/diseases/*.yaml`: stroke, tumour, Alzheimer's, Parkinson's (cortical stage), ALS, MS, TBI, epilepsy. Simple view plus a "Clinician details" toggle. | ✅ |
| R-CL-2 | Upload a patient: lesion mask (MNI), area table (damage / tau-PET SUVR), or a no-scan symptom check with an EEG symmetry index. | ✅ (uploads go to results/uploads only) |
| R-CL-3 | Spread-risk map: the chance each area is reached by day 30, 90 or 180, plus the next areas. | ✅ |
| R-CL-4 | Options race with evidence badges (FDA approved / in trials / model idea) and a dose curve. | ✅ |
| R-CL-5 | The healthy side treats the damaged side: Bridge Builder (ccPAS pair), Mirror Drive (closed loop), Help-or-Hinder, Hand-off. | ✅ |
| R-CL-6 | Disease Builder: make a new tab in the app or by hand (docs/diseases.md). | ✅ |
| R-CL-7 | Answer-first UI: tiles and one sentence, details collapsed. | ✅ |
| R-EXP-10 | Validation against trials: NICHE/E-FIT agrees (independent); VNS-REHAB half agrees (function up, responders the same); CPASS does not agree (see results/validation/report.md). | ✅ run |
| R-DATA | Don't change any data: no new datasets, no retraining. | rule |

### B4. Brain SWAT pipeline (📋 Planned unless noted)
| ID | Step | Requirement |
|---|---|---|
| R-SW-0 | DETECT | Track five signals every window: homotopic FC for the 180 mirror pairs, callosal traffic and its asymmetry, takeover load, a brain-symmetry index, and an inhibition proxy. Compare them with a healthy band (many healthy runs, checked against HCP group and pilot FC). Report lead time, the hidden-damage threshold, the best marker, and a **disorder fingerprint**. A classifier tests whether the signals can tell the disorder types apart. |
| R-SW-0b | DETECT (no scan) | Predict what cheap tests would show: (a) wearable or tapping asymmetry, (b) an EEG-like symmetry index, (c) a crossed-uncrossed reaction-time proxy, (d) blood and skin markers as inputs. Output: the earliest warning per disorder, with a scan vs without one. Leads to a **proposed** phone or computer screening test, which stays simulation-only (see C3). |
| R-SW-1 | IDENTIFY | Inputs: a damage map, the disorder type and the time since onset. Map real ATLAS R2.0 lesions to the 360 areas. Estimate the epicentre of spreading disorders. Output: a "problem card". |
| R-SW-2 | CONTAIN | Each disorder gets its own containment: penumbra rescue within a time window (stroke), lower transport and growth at gatekeeper areas (spreading diseases), a growth cap (tumor), or a lower callosal leak. Search for the **smallest gatekeeper set** and compare it with protecting hubs, random areas or nothing. Report the trade-off of turning down the callosum. |
| R-SW-3 | RECRUIT | Virtual stimulation at one site or a pair of sites, set by sign (excite or inhibit), strength and pairing with practice. A target finder ranks sites. They are always compared with the standard target, a random target, no stimulation and the split brain. |
| R-SW-4 | DOSE | 🔧 Use-dependent recovery: damage heals with use, including use driven by signals from the healthy side. Practice saturates (Lang 2016) and recovery stops at a permanent floor. Therapy modes: physical, imagery, action observation, BCI, sleep replay, VNS, and combinations. Search for the **least help that still reaches the goal**. |
| R-SW-5 | TIME | 🔧 A decaying plasticity window calibrated to the CPASS order, with an adjustable half-life. Containment windows (about 3 h for stroke; earlier is better for spreading diseases). Output: the golden period for each step and each patient. |
| R-SW-6 | PREDICT | `therapy_plan.py --patient <file>` writes a personal plan with recovery curves and **three headline measures**: physical repetitions to 80% function, weeks to 80%, and final function. Each is compared with standard care, no treatment and the split brain, with uncertainty bands. |

### B5. Personalization: patient biomarkers and genes (📋 Planned)
| ID | Requirement |
|---|---|
| R-BIO-1 | Patient biomarkers map to model factors: lesion map, MEP/PREP2 and CST FA (sets reserve), CC FA, homotopic FC, NfL/GFAP, p-tau217, skin α-syn assay, BDNF Val66Met, APOE4, LRRK2/GBA and C9orf72, age, and time since onset |
| R-BIO-2 | **A missing value is never guessed.** It is run over its literature range, and the result is reported as uncertainty. The plan names the "most useful next test". |
| R-BIO-3 | Area-level genes (Allen atlas MAPT, SNCA, TARDBP, APOE) are the same for every patient and are kept separate from personal biomarkers |
| R-BIO-4 | Every biomarker has an evidence-strength label and a citation, checked before use |

### B6. Area atlas: one 360-row table (📋 Planned)
The table has these columns:
- the network (Cole–Anticevic partition)
- the section and function group (Glasser 2016)
- disease-gene expression (Allen atlas, via ENIGMA or abagen)
- plasticity receptors (Hansen 2022 PET atlas)
- Braak and other disease-stage regions (`configs/disorders.yaml`)
- standard clinical stimulation targets (from MNI coordinates)
- callosal degree

Every problem and every answer is reported as Glasser area names.

### B7. Experiments
| ID | Experiment | Status |
|---|---|---|
| R-EXP-1 | Connected vs split brain | ✅ |
| R-EXP-2 | Disorder in the left vs the right hemisphere | ✅ |
| R-EXP-3 | Callosum spreads the disease (`cross_spread`): helping vs spreading | ✅ |
| R-EXP-4 | With vs without plasticity | ✅ |
| R-EXP-5 | Spreading disease vs stroke | ✅ |
| R-EXP-6 | Real vs mirror vs real + mirror callosum | ✅ |
| R-EXP-7 | Which abilities the healthy side rescues | ✅ |
| R-EXP-8 | Support map: all 360 start areas | ✅ |
| R-EXP-9 | Fit to real resting fMRI, with shuffled-wiring and identical-settings controls | ✅ |
| R-EXP-10 | **Validation** against NICHE/E-FIT, VNS-REHAB and CPASS: ✅ run (NICHE agrees; VNS half; CPASS does not). Imagery checked against the Cochrane review (2026-11-27). Still to do: contingent BCI, homotopic FC drop, null tests. | 🔧 |
| R-EXP-11 | Full pipeline vs standard care, plus an **ablation** (each SWAT step switched off in turn) | 📋 |
| R-EXP-12 | Population run (all start areas plus ATLAS patients): how often the best target differs from the standard one, and whether results cluster by disorder, severity or reserve | 📋 |
| R-EXP-13 | Early-warning marker and lead time | 📋 |
| R-EXP-14 | Bimodal-balance sweep: when should the healthy side be excited, and when inhibited? | 📋 |

### B8. Visualization and demo
| ID | Requirement | Status |
|---|---|---|
| R-VIS-1 | **Black background**; left and right hemispheres shown as **two separate 3D models**, each rotatable on its own | ✅ |
| R-VIS-2 | Separate / Together views, with the 150 strongest real callosal fibres and pulses showing which way signals travel | ✅ |
| R-VIS-3 | Connected / Split toggle; colour by damage, by input from the other side, or by activity; area outlines; network view; function colours | ✅ |
| R-VIS-4 | **Click any of the 360 areas** to start a spreading disease or a stroke there (`explore.py`) | ✅ |
| R-VIS-5 | Step buttons for Identify → Contain → Recruit → Dose → Time → Predict, with the containment "cordon" drawn, glowing targets, a repetition counter, damage that fades as it heals, live recovery curves, and sliders for every factor | 📋 |
| R-VIS-6 | Poster figures (1–7 done), plus new SWAT figures | ✅ / 📋 |

### B9. Adjustable factors (all in `configs/*.yaml`, documented in `docs/factors.md` 📋)
- **Callosum and brain:** CC strength, integrity and inhibition; reserve; gain; noise.
- **Lesion:** site, severity, size and type; transport and growth; epicentre.
- **Containment:** containment set, strength and start time; penumbra window.
- **Recovery:** recovery rate; window half-life; saturation; floor.
- **Therapy dose:** repetitions per session and sessions per week; therapy mode.
- **Therapy method settings:** imagery strength; BCI threshold and decoder side; VNS multiplier and pairing; sleep boost.
- **Stimulation:** site, sign, strength, timing and dual-site.
- **Age:** age and reserve scaling.

---

## Part C: Methods, data, and rules

### C1. Data
| Data | Use | Access |
|---|---|---|
| ENIGMA Toolbox HCP group data: brain surfaces, Glasser atlas, structural and functional connectomes | the model's wiring and shape | no login, about 4 MB ✅ |
| HCP-Young Adult 2025, resting fMRI of **2 pilot subjects** ("subject A/B"): 3T, full protocol, no 7T | fitting and checking only | BALSA ConnectomeDB, data-use terms ✅ |
| ATLAS R2.0 stroke lesions (Liew 2022) | real patients | data-use agreement 📋 |
| Allen Human Brain Atlas, Hansen 2022 receptor atlas, Cole–Anticevic network partition | area atlas | public 📋 |
| ADNI / PPMI (optional, later) | real Alzheimer's and Parkinson's validation | data-use agreements 📋 |
| Published trial numbers (`configs/evidence.yaml`) | calibration and validation targets | literature 📋 |

### C2. Data analysis
- Each start area is one case; random seeds are averaged within it.
- Results are reported as the **mean with a 95% bootstrap CI**, plus counts of areas helped, hurt or unchanged.
- Paired comparisons use the same start areas in both conditions.
- **There is always a control:** the split brain, plus shuffled wiring, identical settings, a random target, standard care or no treatment, depending on the experiment.
- Held-out checks use new random noise.
- Results are reported honestly, including the cases where the healthy side does not help. **Help is never forced or tuned toward a desired answer.**

### C3. Risk, safety and ethics (for the ISEF forms; confirm with your fair's SRC/IRB)
- The project is **computational only**: no experiments on people or animals.
- The human data is de-identified and comes from public research datasets used under their data-use terms.
  - Subjects are only ever called "subject A/B".
  - No data, derived data or subject IDs go into the public GitHub repo.
- Some datasets (HCP, ATLAS, ADNI/PPMI) need a signed agreement. **Check whether an adult sponsor or mentor
  must sign**, and whether your fair needs a human-subjects form for secondary data.
- The no-scan screening test (R-SW-0b) is **only proposed and simulated**. Testing it on people needs IRB
  approval first.
- All findings are framed as **testable predictions, not medical advice or clinical proof**.

### C4. Technical constraints and working rules
- Hardware: a laptop with no GPU. Python, with tests run in `pytest` for every change.
- Long runs happen unattended: a Windows scheduled task, resumable after a shutdown or loss of internet.
- Tunable numbers live in `configs/*.yaml`, never hard-coded.
- Every number has an authentic citation (`docs/literature.md`).
- Work is committed in small steps on branch `real-hcp-brain`, with a PR into main.
- Data files are never attached to the chat; they are referred to by disk path.

### C5. Assumptions and limitations (state these on the poster)
- **Wiring and anatomy:**
  - The wiring is a **group average** of many people, not one person's brain.
  - Tractography misses callosal fibres: 78 of 180 left areas, including Broca's area, have no detected link to the right side. That is why the mirror and real + mirror callosums are tested.
  - The template brain is nearly symmetric.
- **Model detail:**
  - Each area is a population average, with no individual neurons and no oscillations.
  - The jobs' area lists come from the literature.
  - The BOLD signal is approximated by smoothing.
  - Fibre length is taken as a straight line.
- **Settings and data:**
  - The spread settings were chosen so that about half the hemisphere is damaged by the end of a run. They were not fitted to patients.
  - The fMRI fit landscape is flat, so the fitted settings are only loosely determined.
  - 2 subjects is a pilot, not proof.
- **Planned modules:**
  - The model's time scale, imagery strength, VNS multiplier, window half-life and containment equivalents are assumptions, and they are swept.
  - The Parkinson's-like model covers the cortex only.

---

## Part D: Timeline and current status

| Phase | Content | Status |
|---|---|---|
| 0 | Real HCP two-hemisphere model, 3D viewer, experiments, fMRI fit, batch, figures, support map, click-to-start | ✅ Done (build target: 2–3 days from 2026-11-21) |
| 1 | Core SWAT: IDENTIFY (virtual patients), RECRUIT, DOSE and TIME, target finder, `therapy_plan.py`; AI Help Predictor; the Clinic (8 disease tabs) | ✅ Done |
| 1b | Calibration to published formulas (healing, bridge, brake, imagery) | ✅ Done 2026-11-27 (docs/calibration.md) |
| 2 | DETECT and CONTAIN | 📋 |
| 3 | Validation (R-EXP-10) and full pipeline vs standard care (R-EXP-11) | 🔧 Trial checks run; re-run batch and support map with calibrated settings; severe-stroke cohort |
| 4 | Real-time demo with step buttons | 📋 |
| 5 | ATLAS real patients and the population run | 📋 (needs the data agreement and download) |
| 6 | Early-warning bonus, bimodal sweep, poster figures | 📋 |
| 7 | Docs at every phase: README, architecture, factors, literature | ongoing |

**Fill in:** the fair date, the proposal (research plan) due date, and the SRC approval date.
ISEF-affiliated fairs usually need SRC approval *before* the experiments start, so check whether the
work already done needs to be declared as prior work or continuation.

---

## Part E: Bibliography
✅ = already used and cited in the project docs. ⚠️ = from our literature review; **verify the exact
numbers and full reference against the primary paper before the proposal is submitted.**

**Data and atlas (✅)**
- Larivière S. et al. (2021) The ENIGMA Toolbox. *Nature Methods* 18:698–700.
- Glasser M.F. et al. (2016) A multi-modal parcellation of human cerebral cortex. *Nature* 536:171–178.
- Van Essen D.C. et al. (2013) The WU-Minn Human Connectome Project: an overview. *NeuroImage* 80:62–79.

**Disease spread (✅)**
- Weickenmeier J. et al. (2019) network Fisher-Kolmogorov model of prion-like spread.
- Schafer A. et al. (2021) network Fisher-Kolmogorov model of prion-like spread.

**Recovery and timing (✅ in code; ⚠️ re-check the numbers)**
- Dromerick A.W. et al. (2021) Critical Period After Stroke Study (CPASS). *PNAS*.
- Lang C.E. et al. (2016) dose-response of repetitions. *Annals of Neurology*.

**Planned data sources (⚠️)**
- Liew S.-L. et al. (2022) ATLAS R2.0, *Scientific Data*.
- Ji J.L. et al. (2019) Cole–Anticevic network partition, *NeuroImage*.
- Hansen J.Y. et al. (2022) receptor atlas, *Nature Neuroscience*.
- Markello R.D. et al. (2021) abagen.

**Disease staging (⚠️)**
- Cho 2016; Schöll 2016; Vogel 2021 (tau staging).
- Brettschneider 2013 (TDP-43).

**Trials and evidence (⚠️)**
- Stimulation trials: NICHE; E-FIT; TRANSPORT2 (*Lancet Neurol* 2025).
- Depression targeting: SAINT.
- VNS: VNS-REHAB.
- BCI: IpsiHand (FDA).
- Meta-analyses of AO+MI, mirror therapy and BCI-FES.
- Anti-tau: bepranemab.
- Stroke neuroprotection: nerinetide.

**Detection and connectivity (⚠️)**
- Idesis 2024 (homotopic FC after stroke).
- Siegel 2016.
- Araque Caballero 2018.
- Schalkamp et al. (2023) *Nature Medicine* (smartwatch Parkinson's).
- ELECTRA-STROKE (brain-symmetry index).
- Ipsilateral silent period studies.

**Tumor (⚠️)**
- Pasquini 2023; Ng 2023 (tumor plasticity).

---

## Part F: Mapping to the proposal (research plan) sections
| Proposal section | Take it from |
|---|---|
| Rationale | A3 |
| Research questions / hypotheses / engineering goal | A4, A5, A6 |
| Procedures | B1–B8, C1 |
| Risk and safety | C3 |
| Data analysis | C2 |
| Expected outcomes / preliminary results | A7 (done) plus H3–H6 (to test) |
| Limitations | C5 |
| Timeline | D |
| Bibliography | E |
