# Real-Time Screen-Based Eye Tracking and Gaze Estimation Using Computer Vision and Machine Learning

B.Tech project. A **webcam-based, personalised, calibration-based** gaze estimation system: it finds the
face and both irises in the webcam image with MediaPipe, computes eye-relative features, maps them to screen
coordinates with a regression model trained on **your own calibration**, and shows the estimated gaze point
on a transparent, click-through overlay together with a control panel (live webcam preview, X/Y, gaze
direction and a small screen monitor).

There is no pre-trained "universal" gaze model. Every user calibrates first (about 1.5-2 minutes), and the
model is only valid for the seating position, screen and camera used during that calibration.

![Live PolyRidge2 vs KRR comparison](docs/images/graph1_polyridge_vs_krr.png)

---

## Contents
1. [How it works](#1-how-it-works)
2. [Repository structure](#2-repository-structure)
3. [Installation (Windows)](#3-installation-windows)
4. [Running the application](#4-running-the-application)
5. [Evaluation](#5-evaluation)
6. [Results](#6-results)
7. [Dataset and model files](#7-dataset-and-model-files)
8. [Tests](#8-tests)
9. [Privacy](#9-privacy)
10. [Limitations](#10-limitations)
11. [Licence](#11-licence)

---

## 1. How it works

```
webcam frame (e.g. 1280x720, not mirrored)
  -> eye_features.FaceFeatureProcessor   MediaPipe Face Landmarker (VIDEO mode): 478 landmarks incl. irises,
                                         head pose, blendshapes
  -> eye_features.extract_features       eye/head features + validity (no face / no iris / blink / non-finite)
  -> gaze_runtime.GazePredictor          8 eye-relative features, fixed order:
                                         r_h_ratio, r_v_axis, r_v_lid, r_openness,
                                         l_h_ratio, l_v_axis, l_v_lid, l_openness
                                         -> StandardScaler -> degree-2 polynomial -> StandardScaler
                                         -> Ridge(alpha=1)   ("PolyRidge2")  => screen fractions (x, y)
  -> pixels = fraction x (screen size - 1)   (physical pixels, DPI-aware)
  -> EMA smoothing (alpha 0.3) -> overlay marker + control panel
```

Workflow of the final application (`eye_tracker_app.py`):

1. **Calibration** (`calibration_posture.py`, built on `calibration_v2.py`): 9 targets x 3 rounds
   (optionally 4), randomised order, motion-gated sampling. Your posture (head yaw/pitch/roll, face position
   and distance) is measured at the start and samples are only taken while you stay close to it.
2. **Quality gate**: the calibration must pass strict checks (enough samples, posture compliance, round
   agreement, leave-one-round-out error) before a model is trained.
3. **Training** (`phase7_change_b.py`): the PolyRidge2 configuration selected in Phase 5
   (`phase5_results/gaze_model_v2.pkl`) is re-fitted on the new calibration and saved in the session folder.
4. **Tracking** (`realtime_gaze_tracking.py`): camera thread -> features -> prediction -> smoothing ->
   overlay and control panel.
5. **Evaluation** (optional): ground-truth test with 13 known targets.

Main modules

| File | Role |
|---|---|
| `eye_tracker_app.py` | **Main application**: calibrate -> quality gate -> train -> track / evaluate |
| `eye_features.py` | MediaPipe processing and feature extraction (shared by every stage) |
| `calibration_v2.py` | 9-point calibration procedure (3 rounds, randomised, motion-gated) |
| `calibration_posture.py` | Posture-consistent calibration and quality gate (default) |
| `verify_calibration_v2.py` | Calibration data quality analysis (also used by the quality gate) |
| `gaze_runtime.py` | Model loading/validation, prediction, coordinates, smoothing, logging |
| `realtime_gaze_tracking.py` | Overlay, control panel, camera thread, evaluation mode |
| `phase7_change_b.py` | Session training, model checks and the official evaluation metric |
| `phase7_instrumentation.py`, `phase7_change_a_analysis.py` | Evaluation instrumentation (head pose, motion) and analysis |
| `model_options.py` | Optional experimental kernel-ridge model (`--model-type krr`) |
| `screen_utils.py` | DPI awareness and physical screen size |
| `train_gaze_model_v2.py` | Phase 5 model comparison / selection (needs the dataset, see section 7) |

The modules stay in the repository root on purpose: they import each other directly and locate their files
relative to their own folder.

## 2. Repository structure

```
BTP-Eye-Tracking/
├── README.md
├── LICENSE                          MIT (project code only)
├── THIRD_PARTY_NOTICES.md           licences of the MediaPipe model files and Python packages
├── third_party_licenses/Apache-2.0.txt   licence text for the MediaPipe model files
├── requirements.txt
├── .gitignore                       keeps personal data out of git
├── eye_tracker_app.py               main application
├── eye_features.py  gaze_runtime.py  realtime_gaze_tracking.py  screen_utils.py
├── calibration_v2.py  calibration_posture.py  verify_calibration_v2.py
├── phase7_change_b.py  phase7_instrumentation.py  phase7_change_a_analysis.py  model_options.py
├── train_gaze_model_v2.py           Phase 5 model selection (needs the dataset)
├── face_landmarker.task             MediaPipe Face Landmarker model (required)
├── calibration_data_v2_meta.json    calibration procedure settings + feature names (no personal data)
├── phase5_results/
│   ├── gaze_model_v2.pkl            reference PolyRidge2 configuration (required)
│   └── gaze_model_v2_config.json
├── gaze_model.pkl                   Phase 0 baseline model (legacy)
├── blaze_face_short_range.tflite    MediaPipe face detector (legacy demo only)
├── legacy/                          Phase 0 prototype scripts (see legacy/README.md)
├── docs/images/                     result figures
├── test_*.py                        automated tests
└── final_results/                   created at run time (sessions, models, logs) - ignored by git
```

## 3. Installation (Windows)

Requirements: Windows 10/11, **Python 3.13** (developed with 3.13.5), a webcam. Tkinter comes with the
standard python.org installer.

```powershell
git clone https://github.com/<your-account>/BTP-Eye-Tracking.git
cd BTP-Eye-Tracking
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

If PowerShell refuses to run `Activate.ps1` ("running scripts is disabled"), allow it for the current window
only with `Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass` and activate again.

`scikit-learn` must stay at the pinned version (1.9.0): the included model file was saved with it.

Check the installation (no webcam needed):

```powershell
python eye_tracker_app.py --help
python test_eye_features.py --selftest
python calibration_v2.py --selftest
```

## 4. Running the application

### 4.1 Fresh calibration, then tracking

```powershell
python eye_tracker_app.py
```

1. **Calibration (about 1.5-2 min).** A fullscreen window shows your webcam image. Sit 50-60 cm from the
   screen, face centred. When it shows **"Face OK"**, press **SPACE**. Look at a centre dot for about 2 s
   (your reference posture is measured), then look at the **red centre** of each dot until it jumps.
   If you move too far from the reference posture, sampling pauses and bars show what to correct
   (green = within the limit, orange = outside); it continues once all bars are green. Rest between rounds
   and press SPACE to continue. **Q/Esc** aborts.
2. **Quality check and training** (automatic). If the calibration fails the quality gate, you are asked to
   repeat it; the reasons are written to `posture_quality.md` in the session folder.
3. **Tracking.** A blue marker shows the estimated gaze point. The control panel shows the live webcam
   preview, status, X/Y, gaze direction (LEFT / RIGHT / UP / DOWN / CENTER), a small screen monitor,
   FPS and latency.
   - Buttons: **Pause/Resume (P)**, **Exit (Q)**. Keys (click the panel first): **S** smoothing on/off,
     **R** also show the raw prediction (orange), **+/-** smoothing strength.
   - Grey marker = last position held for 0.3 s (blink or face lost).
   - "OUTSIDE CALIBRATED RANGE" = you have moved away from your calibration posture: calibrate again.
   - The mouse is never moved or clicked.

Calibration options:

```powershell
python eye_tracker_app.py --calibration-rounds 4     # optional 4th calibration round
python eye_tracker_app.py --calibration v2           # original calibration workflow (without posture gate)
python eye_tracker_app.py --model-type krr           # EXPERIMENTAL kernel-ridge model (see section 6)
python eye_tracker_app.py --help                     # all options
```

### 4.2 Tracking with a previously saved session (no new calibration)

```powershell
python eye_tracker_app.py --list                     # list saved calibration sessions
python eye_tracker_app.py --use-last                 # track with the latest saved session
python eye_tracker_app.py --model final_results\sessions\<session>\gaze_model_session.pkl   # a specific session
python eye_tracker_app.py --use-last --model-type krr   # latest session, EXPERIMENTAL model
```

A saved session only works if you sit as during that calibration (same distance, height, screen and camera).
**Calibrate again whenever you sit differently.**

Everything a session produces (calibration CSV, models, tracking logs, evaluation reports) is written to
`final_results/sessions/session_<date>_<time>/`. This folder contains personal data and is excluded from git.

## 5. Evaluation

```powershell
python eye_tracker_app.py --evaluate                 # fresh calibration + train + evaluate (recommended)
python eye_tracker_app.py --evaluate --use-last      # evaluate the latest saved session
python eye_tracker_app.py --evaluate --use-last --model-type krr   # same session, EXPERIMENTAL model
python eye_tracker_app.py --results                  # table of the evaluations available on this machine
```

`--evaluate` works only with a fresh calibration or the latest saved session (`--use-last`); it cannot be
combined with `--model`. If a new calibration fails the quality gate, no model is saved and a following
`--use-last` would evaluate the previous session, so check the session name the program prints.

The evaluation shows 13 targets (the 9 calibration positions + 4 positions never used for calibration),
2 rounds in the fixed order of seed 1794580128, 1.2 s settle + 2.0 s recording per target. The gaze marker
is hidden so it cannot steer your eyes. Do not change posture between calibration and evaluation.

**Metric.** For every valid frame of the recording phases, the Euclidean distance in screen pixels between
the smoothed prediction (EMA alpha 0.3) and the known target; reported as mean, median, RMSE, X/Y MAE and
jitter. The 95 % confidence interval of the mean is a bootstrap over the 26 target visits. Output:
`final_results/sessions/<session>/evaluation/evaluate_<time>/` (`final_evaluation_report.md`,
`evaluation_report.md`, `tracking_log.csv`, figures).

In a fresh clone, two optional parts of the report are skipped with a note, because their reference data
are private (section 7): the comparison with the historical Phase 6/7 evaluations and the head-pose
analysis relative to the original Phase 3 calibration. The evaluation metrics are not affected.

## 6. Results

All numbers below come from the author's own evaluations on one laptop (1920 x 1080 physical pixels,
125 % display scaling, built-in webcam at 1280 x 720). They are **not** general accuracy figures for other
users or set-ups.

### Cross-validation on calibration data (not an independent test)

From the Phase 5 model selection (`phase5_results/gaze_model_v2.pkl`, 270 calibration samples,
9 targets x 3 rounds). These measure how well the model generalises **within one calibration session**:

| Protocol | Mean error |
|---|---|
| Leave-one-target-out, selected configuration (optimistic: also used for selection) | 120.1 px |
| Leave-one-target-out, nested (unbiased for the selection procedure) | 161.7 px |
| Leave-one-round-out, selected configuration | 112.2 px |

### Independent live evaluations (ground truth, 13 targets x 2 rounds)

Each row is a separate real evaluation with the method of section 5. "Session model" = PolyRidge2 re-fitted
on a calibration made immediately before the evaluation.

| Date | Model | Mean error | Median | 95 % CI of mean | Valid frames (%) |
|---|---|---|---|---|---|
| 2026-11-13 | Phase 5 model (calibrated earlier) | 156.4 px | 130.5 px | 119-195 px | 99.9 % |
| 2026-11-13 | Phase 5 model (same model, another evaluation) | 202.5 px | 178.5 px | 169-238 px | 100 % |
| 2026-11-13 | Session model | 158.8 px | 155.4 px | 140-177 px | 100 % |
| 2026-11-13 | Session model (final application) | 169.3 px | 148.4 px | 140-200 px | 99.7 % |
| 2026-11-22 | Session model, posture-consistent calibration | 135.5 px | 119.1 px | 108-161 px | 97.0 % |
| 2026-11-23 | Session model, 4 calibration rounds (**best**) | **101.3 px** | 98.7 px | 84-118 px | 99.6 % |
| 2026-11-23 | Session model (Trial 1, evaluated 2nd) | 240.8 px | 210.6 px | 204-281 px | 99.3 % |
| 2026-11-23 | Session model (Trial 2, evaluated 1st) | 126.1 px | 110.9 px | 108-146 px | 100 % |

Typical live performance: about 27-29 FPS with about 12-16 ms median processing latency (lower FPS was
recorded in some later sessions).

![Error distribution of the best evaluation](docs/images/graph2_error_distribution_best_eval.png)

**How to read these numbers.** The same software gives quite different results from one session to the next
(for example 101.3 px and 240.8 px with the same method), mainly because the head/eye posture during the
evaluation differs from the calibration posture. A single "accuracy" value would therefore be misleading;
the range above is the honest summary. Around 100-200 px on a 1920 x 1080 screen is enough to tell which
region of the screen is being looked at, not to select small targets.

### Experimental model: Kernel Ridge Regression (RBF)

`--model-type krr` trains a kernel-ridge model (RBF, alpha 0.01, gamma 0.01) on the same calibration and
saves it separately; the default model is unchanged. Live comparison on the same calibration, with the
evaluation order alternated (figure at the top):

| Trial | PolyRidge2 | KRR | Order |
|---|---|---|---|
| 1 | 240.8 px | **152.6 px** | KRR first, PolyRidge2 second |
| 2 | **126.1 px** | 153.3 px | PolyRidge2 first, KRR second |

The result is mixed and in both trials the model evaluated second did worse, so the evaluation order may
explain the difference as much as the model. KRR is therefore **not** shown to be better, and PolyRidge2
remains the default.

## 7. Dataset and model files

### Included in the repository (required)

| File | Purpose |
|---|---|
| `face_landmarker.task` | MediaPipe Face Landmarker model, used by every stage (third-party, Apache-2.0, see `THIRD_PARTY_NOTICES.md`) |
| `phase5_results/gaze_model_v2.pkl` | Reference PolyRidge2 configuration; new calibrations are trained with exactly this configuration |
| `calibration_data_v2_meta.json` | **Reduced** reference metadata: the validated calibration procedure settings and the feature names (no personal or session data) |

If a model file is missing, the official MediaPipe download links are in `THIRD_PARTY_NOTICES.md`.

**What the reduced metadata file is for.** A fresh calibration, tracking and evaluation read only its
`settings` block (`rounds`, `samples_per_visit`, `settle_s`, `interval_s`, `visit_timeout_s`,
`max_face_speed`, `max_head_speed`, `max_eye_speed`). Everything else a session needs is written by the
calibration itself into the session's own `calibration_data_session_meta.json`. The reduced file is **not**
a substitute for the full metadata of the original dataset (see below).

### Calibration dataset (not in the repository)

The author's calibration dataset is **not** stored on GitHub because it contains personal biometric
features. It is available separately:

**Google Drive:** https://drive.google.com/file/d/1OLoB91YoheqDYBC1njOMagExh2hcTJwm/view?usp=sharing

> **Note (to be confirmed by the author):** the exact contents of the Drive file have not been verified for
> this README. The table below lists the files and locations the code expects.

The application itself (calibrate, track, evaluate) does **not** need the dataset. It is only needed to
reproduce the Phase 5 model selection, the optional parts of the evaluation report, and the tests that use
historical data.

| Expected file | Location | Used by |
|---|---|---|
| `calibration_data_v2.csv` | repository root | `train_gaze_model_v2.py`, `verify_calibration_v2.py`, head-pose part of the evaluation report, several tests |
| full `calibration_data_v2_meta.json` (the metadata recorded with that dataset) | repository root, in place of the reduced file | `train_gaze_model_v2.py`, `verify_calibration_v2.py` |
| `calibration_data.csv` | repository root | `legacy/train_gaze_model.py`; optional comparison in `verify_calibration_v2.py`; some tests |

Metadata fields needed **only** to reproduce the dataset analysis, and therefore missing from the reduced file:

- `train_gaze_model_v2.py` needs `screen_w` and `screen_h` (in addition to `feature_columns`, `feature_groups`
  and `feature_set_version`, which the reduced file keeps). With the reduced file it stops with a `KeyError`.
- `verify_calibration_v2.py` (when run on `calibration_data_v2.csv`) also reads `screen_w`, `screen_h`,
  `window_rect`, `created`, `rejected_counts` and `incomplete_visits`; with the reduced file its screen and
  window checks cannot pass and its report would be misleading.

Use the full metadata file that belongs to the dataset for these two scripts. The full file also contains
the `settings` block, so the application keeps working with it.

Reproducing the Phase 5 model selection (dataset and full metadata in place):

```powershell
python verify_calibration_v2.py          # writes verification_v2/ (tables used by the next step)
python train_gaze_model_v2.py            # writes phase5_results/; an existing gaze_model_v2.pkl is renamed to a timestamped backup first
```

Your own calibrations are created by the application in `final_results/sessions/`; they are never uploaded.

## 8. Tests

**Tests for a fresh public clone** (no webcam, no private data; all of these pass):

```powershell
python test_eye_features.py --selftest
python calibration_v2.py --selftest
python -m unittest -v test_posture_freshness test_webcam_preview test_gaze_panel
```

Optional GUI tests (they briefly open the control panel and the transparent overlay; no webcam):

```powershell
$env:GAZE_TEST_GUI="1"; python -m unittest -v test_webcam_preview test_gaze_panel; Remove-Item Env:GAZE_TEST_GUI
```

Other test modules and what they need:

| Module | Runs in a public clone? | Needs |
|---|---|---|
| `test_posture_freshness`, `test_webcam_preview`, `test_gaze_panel` | yes, all pass | GUI parts only with `GAZE_TEST_GUI=1` |
| `test_calibration_posture` | partly | private historical calibration sessions and datasets; one webcam test (`GAZE_TEST_WEBCAM=1`) |
| `test_eye_tracker_app` | partly | private calibration data and recorded sessions; one GUI test |
| `test_realtime_gaze_tracking` | partly | `calibration_data_v2.csv` and other private files (checksum checks); one webcam and one GUI test |
| `test_model_options` | partly | a private recorded session and the unpublished `accuracy_improvement/` analysis folder |
| `test_phase7_change_b` | partly (the two calibration-settings tests pass) | private datasets and historical evaluation logs |
| `test_phase7_change_a` | no (cannot be imported without the private dataset) | private datasets and historical evaluation logs |

Notes:
- In a public clone the data-dependent tests fail with "file not found" or checksum errors. This is expected
  and not a software fault. With the author's complete private data, the full suite passes
  (187 tests, 3 skipped webcam/hardware tests).
- When those tests fail for lack of data they can leave empty test folders behind
  (`final_results/sessions/session_99990101_000000_test`, `phase7_results/change_b/_test_*`). Both are
  ignored by git and can be deleted.
- Webcam tests are opt-in: `$env:GAZE_TEST_WEBCAM="1"` (they need a person in front of the webcam).
- The tests check that the software works correctly. They do **not** measure gaze accuracy; only the
  evaluation procedure (section 5) does.
- Verification status of this public version: automated tests, CLI start-up and the evaluation report
  logic (with a recorded evaluation) were checked; a complete webcam run (calibration, tracking and
  evaluation) from a fresh clone has **not** been verified.

## 9. Privacy

Calibration data, tracking logs and session models describe a person's eyes and head pose. The
`.gitignore` excludes `calibration_data*.csv`, `final_results/`, tracking logs, session models and webcam
captures. Check `git status` before every commit.

## 10. Limitations

- Personalised: every user must calibrate; a model is only valid for the posture, screen and camera used.
- Head movement is not compensated. Changes in distance, height or tilt reduce accuracy: calibrate again.
- Accuracy is region-level (see section 6); corner targets are least accurate.
- Developed and evaluated by one user on one laptop (Windows, 1920 x 1080 at 125 % scaling).

## 11. Licence

The project's own code and documentation are released under the MIT licence (`LICENSE`). The MediaPipe model
files (Apache License 2.0, copy in `third_party_licenses/Apache-2.0.txt`) and the Python packages are
third-party work under their own licences (`THIRD_PARTY_NOTICES.md`); the MIT licence does not apply to them.
