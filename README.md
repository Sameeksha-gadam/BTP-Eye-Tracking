# Real-Time Screen-Based Eye Tracking and Gaze Estimation Using Computer Vision and Machine Learning

## 1. About the Project

This is my B.Tech project, where I developed a webcam-based eye-tracking system that estimates where a person is looking on a computer screen.

The system uses **OpenCV and MediaPipe** to detect the face and iris positions. It extracts features from both eyes and uses a machine learning model to predict the gaze position in screen coordinates.

A calibration process is performed before tracking. During calibration, the user looks at different points on the screen, and the system collects eye-related data to train a personalised model.

The predicted gaze position is displayed using a marker on the screen, along with a control panel showing the webcam preview, X and Y coordinates, and gaze direction.

The system is personalised, so each user needs to perform calibration before using it.

## 2. Technologies Used

- **Python** – Main programming language
- **OpenCV** – Image processing
- **MediaPipe Face Landmarker** – Face and iris landmark detection
- **NumPy and Pandas** – Data processing
- **Scikit-learn** – Machine learning and regression models
- **Tkinter** – Control panel and application interface

## 3. How the System Works

The project follows these main steps:

1. **Face and Iris Detection:** The webcam captures the user's face, and MediaPipe detects facial landmarks and iris positions.
2. **Feature Extraction:** Eye-relative features are calculated from the detected landmarks.
3. **Calibration:** The user looks at 9 different screen positions over 3 rounds. The system collects 270 samples.
4. **Model Training:** A regression model is trained using the collected calibration data.
5. **Gaze Estimation:** The trained model predicts the screen coordinates (X, Y) based on the extracted eye features.
6. **Real-Time Tracking:** The predicted position is displayed on the screen using a marker. EMA smoothing is applied to reduce sudden changes.

### Machine Learning Models

The main model used in the application is **Polynomial Ridge Regression (PolyRidge2)**.

Its processing pipeline is:

`StandardScaler → Polynomial Features (Degree 2) → StandardScaler → Ridge Regression`

An additional model, **Kernel Ridge Regression (KRR)** with an RBF kernel, was also tested experimentally.

## 4. Installation and Execution

### Requirements

- Windows 10/11
- Python 3.13
- Webcam

### Installation

Clone the repository:

```powershell
git clone https://github.com/<your-account>/BTP-Eye-Tracking.git
cd BTP-Eye-Tracking
```

Create and activate a virtual environment:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

Install the required packages:

```powershell
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

### Run the application

To start with a new calibration:

```powershell
python eye_tracker_app.py
```

To use the latest saved calibration:

```powershell
python eye_tracker_app.py --use-last
```

To evaluate the model:

```powershell
python eye_tracker_app.py --evaluate
```

To view available options:

```powershell
python eye_tracker_app.py --help
```

## 5. Results

The system was tested on my laptop with the following setup:

| Parameter | Value |
|---|---|
| Screen resolution | 1920 × 1080 |
| Display scaling | 125% |
| Webcam resolution | 1280 × 720 |
| Calibration points | 9 |
| Calibration rounds | 3 (4 in one experiment) |
| Calibration samples | 270 |
| Evaluation points | 13 |

### 5.1 Calibration Model Selection Results

The following results were obtained during Phase 5 model selection using the 270 calibration samples.

| Evaluation Method | Mean Error |
|---|---:|
| Leave-One-Target-Out (selected configuration) | 120.1 px |
| Nested Leave-One-Target-Out | 161.7 px |
| Leave-One-Round-Out | 112.2 px |

These results are from cross-validation on calibration data and are not independent test results.

### 5.2 Independent Evaluation Results

The model was also evaluated using 13 known screen positions, including 9 calibration positions and 4 additional positions.

| Date | Model / Experiment | Mean Error | Median Error | Valid Frames |
|---|---|---:|---:|---:|
| 13 Nov 2026 | Phase 5 model | 156.4 px | 130.5 px | 99.9% |
| 13 Nov 2026 | Phase 5 model (second evaluation) | 202.5 px | 178.5 px | 100% |
| 13 Nov 2026 | Session model | 158.8 px | 155.4 px | 100% |
| 13 Nov 2026 | Session model (final application) | 169.3 px | 148.4 px | 99.7% |
| 22 Nov 2026 | Posture-consistent calibration | 135.5 px | 119.1 px | 97.0% |
| 23 Nov 2026 | Session model (4 calibration rounds) | 101.3 px | 98.7 px | 99.6% |
| 23 Nov 2026 | Session model (Trial 1) | 240.8 px | 210.6 px | 99.3% |
| 23 Nov 2026 | Session model (Trial 2) | 126.1 px | 110.9 px | 100% |

The best result in these experiments was a mean error of **101.3 pixels**, obtained using 4 calibration rounds.

The application generally ran at approximately 27–29 FPS, with median processing latency of around 12–16 ms in the recorded tests.

### 5.3 PolyRidge2 and KRR Comparison

Kernel Ridge Regression (KRR) was tested as an alternative to the default PolyRidge2 model. Both models were evaluated using the same calibration data, with the evaluation order alternated.

| Trial | PolyRidge2 Mean Error | KRR Mean Error |
|---|---:|---:|
| 1 | 240.8 px | 152.6 px |
| 2 | 126.1 px | 153.3 px |

The results were mixed. The model tested second performed worse in both trials, so the evaluation order may have influenced the results. Therefore, KRR was not found to be consistently better than PolyRidge2, which remains the default model.

**Note:** All results are from experiments conducted by one user on one laptop. The performance can vary depending on calibration quality, head position, camera placement, and lighting. The system is currently more suitable for identifying general screen regions than selecting very small targets.

## 6. Repository Structure

```text
BTP-Eye-Tracking/
│
├── README.md
├── requirements.txt
├── LICENSE
├── THIRD_PARTY_NOTICES.md
│
├── eye_tracker_app.py
├── eye_features.py
├── gaze_runtime.py
├── realtime_gaze_tracking.py
├── screen_utils.py
│
├── calibration_v2.py
├── calibration_posture.py
├── verify_calibration_v2.py
│
├── phase7_change_b.py
├── phase7_instrumentation.py
├── phase7_change_a_analysis.py
├── model_options.py
├── train_gaze_model_v2.py
│
├── face_landmarker.task
├── calibration_data_v2_meta.json
│
├── phase5_results/
│   ├── gaze_model_v2.pkl
│   └── gaze_model_v2_config.json
│
├── legacy/
├── docs/
└── final_results/
```

The `final_results/` folder is generated when the application runs. It stores calibration sessions, trained models, tracking logs, and evaluation reports.

## 7. Dataset and Model Files

The project includes the MediaPipe Face Landmarker model and the reference PolyRidge2 model configuration.

The original calibration dataset is not included in the public repository because it contains personal eye-related data.

It is available separately:

[Calibration Dataset – Google Drive](https://drive.google.com/file/d/1OLoB91YoheqDYBC1njOMagExh2hcTJwm/view?usp=sharing)

The application can perform new calibration, tracking, and evaluation without the original dataset. The original dataset is mainly needed to reproduce the earlier model selection experiments and some historical analysis.

## 8. Limitations and Future Improvements

- Each user needs to perform calibration before tracking.
- Changes in head position, sitting distance, or camera position can affect the results.
- The system is currently tested mainly on one laptop and one user.
- The accuracy is suitable for estimating general screen regions but needs improvement for smaller targets.

Future work can focus on improving accuracy, handling head movements, making calibration more reliable, and testing the system with more users.

## 9. Licence

The project's own code and documentation are released under the MIT Licence.

The MediaPipe model files use the Apache License 2.0. Details about third-party components are available in `THIRD_PARTY_NOTICES.md`.