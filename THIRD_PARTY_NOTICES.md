# Third-party notices

The MIT licence in `LICENSE` applies only to this project's own source code and documentation.
The items below are third-party work and remain under their own licences.

## Model files included in this repository

Both files are redistributed **unmodified**; they are byte-identical to Google's official downloads
(SHA-256 checked on 2026-11-27).

| File | Contents | Used by | Licence |
|---|---|---|---|
| `face_landmarker.task` | Google MediaPipe Face Landmarker bundle: BlazeFace short-range face detector, Face Mesh V2 landmark model, Blendshape V2 model | `eye_features.py` (the whole application) | Apache License, Version 2.0 |
| `blaze_face_short_range.tflite` | Google MediaPipe BlazeFace short-range face detector | `legacy/face_detector.py` only | Apache License, Version 2.0 |

Licence source: each of Google's model cards states "LICENSED UNDER Apache License, Version 2.0":

- BlazeFace (short range): https://storage.googleapis.com/mediapipe-assets/MediaPipe%20BlazeFace%20Model%20Card%20(Short%20Range).pdf
- Face Mesh V2: https://storage.googleapis.com/mediapipe-assets/Model%20Card%20MediaPipe%20Face%20Mesh%20V2.pdf
- Blendshape V2: https://storage.googleapis.com/mediapipe-assets/Model%20Card%20Blendshape%20V2.pdf

A copy of the Apache License 2.0 is included in `third_party_licenses/Apache-2.0.txt`
(also at https://www.apache.org/licenses/LICENSE-2.0).

Official download locations:

- Face Landmarker: https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task
  (documentation: https://ai.google.dev/edge/mediapipe/solutions/vision/face_landmarker)
- Face Detector, BlazeFace short range: https://storage.googleapis.com/mediapipe-models/face_detector/blaze_face_short_range/float16/1/blaze_face_short_range.tflite
  (documentation: https://ai.google.dev/edge/mediapipe/solutions/vision/face_detector)

The model cards list out-of-scope applications, including any form of surveillance or identity recognition
and human life-critical decisions. This project uses the models only to estimate where a calibrated user is
looking on their own screen.

## Python packages (installed with pip, not included in this repository)

| Package | Licence |
|---|---|
| mediapipe | Apache-2.0 |
| opencv-python | Apache-2.0 (OpenCV); the wheels bundle further components, see the package |
| numpy | BSD-3-Clause |
| pandas | BSD-3-Clause |
| scikit-learn | BSD-3-Clause |
| scipy | BSD-3-Clause |
| joblib | BSD-3-Clause |
| matplotlib | Matplotlib License (PSF-based) |
| pillow | MIT-CMU (HPND) |
| tkinter (Python standard library) | Python Software Foundation License |

The package licences in this table were not individually verified for this repository; the licence of each
package is the one given by the package itself.
