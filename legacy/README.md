# Legacy prototypes (Phase 0)

The first prototype of the project, kept for completeness. **Not used by the final application.**

| File | What it does |
|---|---|
| `face_detector.py` | MediaPipe BlazeFace face-detection demo (uses `blaze_face_short_range.tflite`) |
| `face_landmarker.py` | MediaPipe Face Landmarker demo; writes iris pixel coordinates to `iris_coordinates.csv` |
| `calibration.py` | First 9-point calibration; writes raw iris pixel coordinates to `calibration_data.csv` |
| `train_gaze_model.py` | Baseline LinearRegression on raw iris pixels; writes `gaze_model.pkl` |

The scripts use file names relative to the current folder, so run them **from the repository root**,
for example `python legacy/face_detector.py`. They need a webcam.

Notes:
- `calibration_data.csv` and `iris_coordinates.csv` contain personal data and are excluded by `.gitignore`.
- Running `train_gaze_model.py` overwrites `gaze_model.pkl` in the repository root (the baseline model
  that is kept there because some tests check it).
