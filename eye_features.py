"""
eye_features.py
===============

Shared eye-feature extraction for the eye-tracking project.

This ONE module is imported by calibration (calibration_v2.py), training
(train_gaze_model_v2.py) and real-time prediction (realtime_gaze.py), so the
exact same features are computed in every stage of the pipeline.

Pipeline for one webcam frame
-----------------------------
1. The raw (NOT mirrored) BGR frame goes to MediaPipe Face Landmarker
   (VIDEO mode). The landmarker returns:
     * 478 normalised landmarks (0-467 face mesh, 468-477 irises)
     * 52 face blendshape scores (including eyeLook* gaze-related scores)
     * a 4x4 facial transformation matrix (head pose)
2. Normalised landmark coordinates are converted to PIXELS. MediaPipe divides
   x by the image width and y by the image height, so ratios and angles
   computed directly in normalised units would be distorted on a 16:9 image.
3. Geometric features are computed for each eye in an eye-centred coordinate
   frame (see `_eye_geometry`). Head-pose features are computed separately.
4. A quality check rejects frames with no face, missing iris landmarks,
   degenerate eyes, blinks or non-finite values.

Mirroring convention
--------------------
Frames are processed WITHOUT flipping. Flip only the image you DISPLAY.
Then MediaPipe's "RIGHT" eye really is the subject's right eye, and the head
pose matrix is not mirrored. In the raw camera image, the subject's right eye
appears on the LEFT side of the image.

Landmark indices
----------------
The indices below were verified against
`mediapipe.tasks.vision.FaceLandmarksConnections` in the installed MediaPipe:

  RIGHT_EYE contour = two 9-point chains, both running 33 -> 133:
      33-7-163-144-145-153-154-155-133   and   33-246-161-160-159-158-157-173-133
      -> 33 and 133 are the eye CORNERS (chain end-points)
      -> 145 and 159 are the MIDPOINTS of the two eyelid chains
  LEFT_EYE contour  = two chains, both running 263 -> 362:
      263-249-390-373-374-380-381-382-362   and   263-466-388-387-386-385-384-398-362
      -> 263 and 362 are the corners, 374 and 386 are the eyelid midpoints
  RIGHT_IRIS ring = 469-472, LEFT_IRIS ring = 474-477.
  468 / 473 are the iris centres (not part of any connection; first index of
  each 5-landmark iris block).

The code does NOT depend on which corner is "inner" or "outer", or on which
lid point is "upper" or "lower". Corners are ordered by their image x
coordinate, and eyelid points are handled order-independently.
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

# Feature definitions (shared by calibration, training and prediction)

FEATURE_SET_VERSION = "v2.0"

PROJECT_DIR = Path(__file__).resolve().parent
DEFAULT_MODEL_PATH = PROJECT_DIR / "face_landmarker.task"

NUM_LANDMARKS_WITH_IRIS = 478  # 468 face-mesh points + 10 iris points

# Verified landmark indices (see module docstring).
EYES = {
    # "r" = subject's right eye (MediaPipe RIGHT_EYE / RIGHT_IRIS)
    "r": {"corners": (33, 133), "lids": (159, 145),
          "iris": (468, 469, 470, 471, 472)},
    # "l" = subject's left eye (MediaPipe LEFT_EYE / LEFT_IRIS)
    "l": {"corners": (362, 263), "lids": (386, 374),
          "iris": (473, 474, 475, 476, 477)},
}

# Blendshape categories that MediaPipe estimates specifically for eye gaze.
# Looked up BY NAME at run time, never by position.
GAZE_BLENDSHAPES = [
    "eyeLookInLeft", "eyeLookOutLeft", "eyeLookUpLeft", "eyeLookDownLeft",
    "eyeLookInRight", "eyeLookOutRight", "eyeLookUpRight", "eyeLookDownRight",
]

# Feature groups. The training script can compare groups (ablation study).
FEATURE_GROUPS = {
    # Absolute iris centres in image pixels. Same information as the original
    # calibration_data.csv, kept ONLY so the old baseline can be reproduced
    # on the new dataset for a fair comparison.
    "raw_iris": ["r_iris_px_x", "r_iris_px_y", "l_iris_px_x", "l_iris_px_y"],

    # Eye-in-head features (dimensionless, normalised by eye width/height).
    "eye": [
        "r_h_ratio", "r_v_axis", "r_v_lid", "r_openness",
        "l_h_ratio", "l_v_axis", "l_v_lid", "l_openness",
    ],

    # Head pose and head position.
    "head": [
        "head_yaw", "head_pitch", "head_roll",
        "face_x", "face_y", "face_scale",
    ],

    # MediaPipe's learned gaze blendshape scores (0..1).
    "blend": [f"bs_{name}" for name in GAZE_BLENDSHAPES],
}

ALL_FEATURE_NAMES = [name for group in FEATURE_GROUPS.values() for name in group]

# Quality thresholds. Tune them with test_eye_features.py if needed.
MIN_EYE_WIDTH_PX = 6.0      # smaller eyes are too far away to measure reliably
BLINK_OPENNESS = 0.12       # eye height / eye width below this = blink
MAX_H_RATIO_DEVIATION = 0.6 # iris must lie roughly between the corners


def feature_names(groups) -> list[str]:
    """Return the ordered feature-column names for a list of group names."""
    names = []
    for group in groups:
        if group not in FEATURE_GROUPS:
            raise KeyError(f"Unknown feature group '{group}'. "
                           f"Available: {list(FEATURE_GROUPS)}")
        names.extend(FEATURE_GROUPS[group])
    return names


# Result container

@dataclass
class FeatureResult:
    """Output of feature extraction for a single frame."""
    valid: bool
    reason: str                       # "ok" or why the frame was rejected
    features: dict = field(default_factory=dict)
    # Pixel coordinates of key points for drawing and debugging.
    debug: dict = field(default_factory=dict)

    def vector(self, names) -> np.ndarray:
        """Return features as a 1-D array in the given column order."""
        return np.array([self.features.get(n, np.nan) for n in names],
                        dtype=float)


# Geometry helpers

def _to_pixels(face_landmarks, width: int, height: int) -> np.ndarray:
    """Convert MediaPipe normalised landmarks to an (N, 2) pixel array."""
    return np.array([[lm.x * width, lm.y * height] for lm in face_landmarks],
                    dtype=float)


def _eye_geometry(pts: np.ndarray, eye: dict) -> dict:
    """
    Compute eye-in-head features for one eye.

    Eye coordinate frame:
        c1, c2 : the two eye corners, c1 = the one further LEFT in the image
        u      : unit vector from c1 to c2 (the eye's horizontal axis)
        n      : u rotated by +90 deg (points DOWN in the image for an
                 upright face), the eye's vertical axis
        m      : midpoint of the corners (a stable point fixed to the skull)
        W      : eye width = |c2 - c1| in pixels

    Features (all dimensionless, so they do not change with camera distance):
        h_ratio  = ((iris - c1) . u) / W
                   0 = at c1, 1 = at c2, ~0.5 = centred. In the raw camera
                   image, looking towards the subject's RIGHT moves the iris
                   towards image-left, so h_ratio DECREASES.
        v_axis   = ((iris - m) . n) / W
                   Vertical iris offset from the corner line, measured in eye
                   widths. Positive = lower in the image (looking down).
                   The corners do not move with gaze, so this is a stable
                   vertical reference.
        v_lid    = position of the iris between the two eyelid midpoints,
                   0 = at the upper lid, 1 = at the lower lid.
                   This is intuitive, but the upper eyelid partly follows
                   vertical gaze, so it complements v_axis rather than
                   replacing it.
        openness = eyelid gap / W (eye aspect ratio). Captures eyelid
                   movement that accompanies vertical gaze, and detects
                   blinks.
    """
    a, b = pts[eye["corners"][0]], pts[eye["corners"][1]]
    c1, c2 = (a, b) if a[0] <= b[0] else (b, a)

    iris = pts[list(eye["iris"])].mean(axis=0)  # mean of centre + 4 ring points

    vec = c2 - c1
    width = float(np.hypot(*vec))
    if width < MIN_EYE_WIDTH_PX:
        return {"ok": False, "reason": "eye_too_small", "iris": iris,
                "width": width}

    u = vec / width
    n = np.array([-u[1], u[0]])
    m = (c1 + c2) / 2.0

    h_ratio = float(np.dot(iris - c1, u) / width)
    iris_n = float(np.dot(iris - m, n))
    v_axis = iris_n / width

    # Order-independent eyelid handling: project both lid points onto n.
    lid_a = float(np.dot(pts[eye["lids"][0]] - m, n))
    lid_b = float(np.dot(pts[eye["lids"][1]] - m, n))
    top, bottom = min(lid_a, lid_b), max(lid_a, lid_b)
    gap = bottom - top
    openness = gap / width
    v_lid = (iris_n - top) / gap if gap > 1e-6 else float("nan")

    return {
        "ok": True, "reason": "ok",
        "iris": iris, "c1": c1, "c2": c2,
        "lids": (pts[eye["lids"][0]], pts[eye["lids"][1]]),
        "width": width, "h_ratio": h_ratio, "v_axis": v_axis,
        "v_lid": float(v_lid), "openness": float(openness),
    }


def _head_pose_from_matrix(matrix) -> tuple[float, float, float]:
    """
    Extract yaw, pitch and roll (degrees) from MediaPipe's 4x4 facial
    transformation matrix (canonical face model -> camera coordinates).

    The upper-left 3x3 block is the rotation (columns are normalised in case
    the matrix also contains scale). Decomposition used: R = Rz(roll) *
    Ry(yaw) * Rx(pitch). The exact Euler convention matters less than using
    the same convention everywhere, which this shared function guarantees.
    """
    mat = np.asarray(matrix, dtype=float).reshape(4, 4)
    rot = mat[:3, :3].copy()
    norms = np.linalg.norm(rot, axis=0)
    if np.any(norms < 1e-9):
        return float("nan"), float("nan"), float("nan")
    rot /= norms

    yaw = math.degrees(math.asin(max(-1.0, min(1.0, -rot[2, 0]))))
    pitch = math.degrees(math.atan2(rot[2, 1], rot[2, 2]))
    roll = math.degrees(math.atan2(rot[1, 0], rot[0, 0]))
    return yaw, pitch, roll


# Main feature-extraction function (pure: no camera or model inside)

def extract_features(face_landmarks, image_width: int, image_height: int,
                     transform_matrix=None, blendshapes=None,
                     blink_threshold: float = BLINK_OPENNESS) -> FeatureResult:
    """
    Compute every feature in ALL_FEATURE_NAMES for one detected face.

    Parameters
    ----------
    face_landmarks   : list of 478 MediaPipe NormalizedLandmark (one face)
    image_width/height : size of the frame that was given to MediaPipe
    transform_matrix : 4x4 facial transformation matrix, or None
    blendshapes      : list of MediaPipe Category objects, or None
    blink_threshold  : openness below which the frame counts as a blink

    Returns a FeatureResult. When valid is False, `reason` explains why, and
    the frame must NOT be used for calibration or prediction.
    """
    if face_landmarks is None or len(face_landmarks) == 0:
        return FeatureResult(False, "no_face")
    if len(face_landmarks) < NUM_LANDMARKS_WITH_IRIS:
        return FeatureResult(False, "no_iris_landmarks")

    pts = _to_pixels(face_landmarks, image_width, image_height)
    feats: dict[str, float] = {}
    debug: dict = {}

    # Eye features
    eye_geo = {}
    for side, eye in EYES.items():
        geo = _eye_geometry(pts, eye)
        if not geo["ok"]:
            return FeatureResult(False, geo["reason"], debug={"eyes": {}})
        eye_geo[side] = geo
        feats[f"{side}_iris_px_x"] = float(geo["iris"][0])
        feats[f"{side}_iris_px_y"] = float(geo["iris"][1])
        feats[f"{side}_h_ratio"] = geo["h_ratio"]
        feats[f"{side}_v_axis"] = geo["v_axis"]
        feats[f"{side}_v_lid"] = geo["v_lid"]
        feats[f"{side}_openness"] = geo["openness"]
    debug["eyes"] = eye_geo

    # Head position and scale (model-free, from the 468 face-mesh points)
    face_pts = pts[:468]
    feats["face_x"] = float(face_pts[:, 0].mean() / image_width)
    feats["face_y"] = float(face_pts[:, 1].mean() / image_height)
    # Distance between the two eye-corner midpoints, relative to image width.
    # It grows as the user moves closer to the camera.
    mid_r = (eye_geo["r"]["c1"] + eye_geo["r"]["c2"]) / 2.0
    mid_l = (eye_geo["l"]["c1"] + eye_geo["l"]["c2"]) / 2.0
    feats["face_scale"] = float(np.hypot(*(mid_l - mid_r)) / image_width)

    # Head rotation (from MediaPipe's transformation matrix)
    if transform_matrix is not None:
        yaw, pitch, roll = _head_pose_from_matrix(transform_matrix)
    else:
        yaw = pitch = roll = float("nan")
    feats["head_yaw"], feats["head_pitch"], feats["head_roll"] = yaw, pitch, roll

    # Gaze blendshapes (looked up by name)
    scores = {}
    if blendshapes:
        scores = {c.category_name: float(c.score) for c in blendshapes}
    for name in GAZE_BLENDSHAPES:
        feats[f"bs_{name}"] = scores.get(name, float("nan"))

    # Quality checks
    for side in ("r", "l"):
        if eye_geo[side]["openness"] < blink_threshold:
            return FeatureResult(False, "blink", feats, debug)
        if abs(eye_geo[side]["h_ratio"] - 0.5) > MAX_H_RATIO_DEVIATION:
            # Iris outside its own eye means a landmark failure.
            return FeatureResult(False, "iris_outside_eye", feats, debug)

    non_finite = [k for k, v in feats.items() if not math.isfinite(v)]
    if non_finite:
        return FeatureResult(False, "non_finite:" + ",".join(non_finite),
                             feats, debug)

    return FeatureResult(True, "ok", feats, debug)


# MediaPipe wrapper used by calibration and real-time scripts

class FaceFeatureProcessor:
    """
    Wraps MediaPipe Face Landmarker (VIDEO mode) + extract_features().

    Usage:
        with FaceFeatureProcessor() as proc:
            result = proc.process(frame_bgr)   # raw, NOT mirrored frame
    """

    def __init__(self, model_path=DEFAULT_MODEL_PATH,
                 blink_threshold: float = BLINK_OPENNESS):
        import mediapipe as mp  # imported here so the pure functions work without it

        model_path = Path(model_path)
        if not model_path.is_file():
            raise FileNotFoundError(f"MediaPipe model not found: {model_path}")

        self._mp = mp
        self.blink_threshold = blink_threshold
        options = mp.tasks.vision.FaceLandmarkerOptions(
            base_options=mp.tasks.BaseOptions(model_asset_path=str(model_path)),
            running_mode=mp.tasks.vision.RunningMode.VIDEO,
            num_faces=1,
            output_face_blendshapes=True,
            output_facial_transformation_matrixes=True,
        )
        self._landmarker = mp.tasks.vision.FaceLandmarker.create_from_options(options)
        self._last_ts = -1
        self.last_landmarks = None

    def _timestamp_ms(self) -> int:
        # VIDEO mode needs strictly increasing REAL timestamps. MediaPipe uses
        # them for temporal tracking, so a fake "frame * 33" clock can
        # misrepresent the real frame rate.
        ts = int(time.perf_counter() * 1000)
        if ts <= self._last_ts:
            ts = self._last_ts + 1
        self._last_ts = ts
        return ts

    def process(self, frame_bgr) -> FeatureResult:
        import cv2

        if frame_bgr is None or frame_bgr.size == 0:
            return FeatureResult(False, "empty_frame")

        h, w = frame_bgr.shape[:2]
        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        image = self._mp.Image(image_format=self._mp.ImageFormat.SRGB, data=rgb)
        result = self._landmarker.detect_for_video(image, self._timestamp_ms())

        faces = getattr(result, "face_landmarks", None) or []
        if not faces:
            self.last_landmarks = None
            return FeatureResult(False, "no_face")

        landmarks = faces[0]
        self.last_landmarks = landmarks
        matrices = getattr(result, "facial_transformation_matrixes", None) or []
        shapes = getattr(result, "face_blendshapes", None) or []

        return extract_features(
            landmarks, w, h,
            transform_matrix=matrices[0] if matrices else None,
            blendshapes=shapes[0] if shapes else None,
            blink_threshold=self.blink_threshold,
        )

    def close(self):
        if self._landmarker is not None:
            self._landmarker.close()
            self._landmarker = None

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()


# Webcam helper (Windows-friendly)

def open_camera(index: int = 0, width: int = 1280, height: int = 720):
    """
    Open a webcam. On Windows, DirectShow (CAP_DSHOW) usually opens faster
    and supports resolution changes, so try it first. Then try Media
    Foundation, then OpenCV's default backend.

    A higher resolution gives more pixels per eye. This matters because
    eye-in-head movement is only a few pixels at 640x480.
    Returns an opened cv2.VideoCapture, or raises RuntimeError.
    """
    import sys
    import cv2

    backends = [cv2.CAP_ANY]
    if sys.platform.startswith("win"):
        backends = [cv2.CAP_DSHOW, cv2.CAP_MSMF, cv2.CAP_ANY]

    for backend in backends:
        cap = cv2.VideoCapture(index, backend)
        if not cap.isOpened():
            cap.release()
            continue
        if width and height:
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
        ok, frame = cap.read()
        if ok and frame is not None:
            return cap
        cap.release()

    raise RuntimeError(f"Could not open webcam index {index}. Close other apps "
                       "using the camera or try a different index.")
