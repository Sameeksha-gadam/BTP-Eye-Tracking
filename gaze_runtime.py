"""
gaze_runtime.py
===============

GUI-free core of the real-time gaze estimator (Phase 6).

    webcam frame
        -> eye_features.FaceFeatureProcessor   (SAME code as calibration/training)
        -> FeatureResult (26 features + validity)
        -> GazePredictor   (saved Phase 5 pipeline, the 8 B_eye features in saved order)
        -> screen fraction [fx, fy]  (unclamped)
        -> pixels: px = fraction * (size - 1)   (SAME rule as calibration labels)
        -> EMASmoother (optional)
        -> GazeSample (raw + smoothed + clamped display position + status)

Nothing here opens windows, so every part can be unit-tested.
"""

from __future__ import annotations

import csv
import math
import time
from dataclasses import dataclass, field, asdict
from pathlib import Path

import numpy as np

import eye_features as ef

DEFAULT_MODEL_PATH = ef.PROJECT_DIR / "phase5_results" / "gaze_model_v2.pkl"
RANGE_MARGIN = 0.10        # tolerance outside the calibration range, as a fraction of that range
SMOOTH_INPUT_MARGIN = 0.20 # smoother input is limited to 20 % beyond the screen edges
RESULTS_DIR = ef.PROJECT_DIR / "phase6_results"
REQUIRED_BUNDLE_KEYS = ("pipeline", "feature_names", "feature_set_version",
                        "blink_threshold", "calibration_screen", "output")
STATUS_TRACKING = "tracking"


class ModelLoadError(RuntimeError):
    """The saved model bundle is missing or incompatible with this code."""


class NonFiniteFeatureError(ValueError):
    """A model input feature is NaN or infinite."""


class PredictionError(RuntimeError):
    """The pipeline failed or returned a non-finite prediction."""


# Coordinate conversion (same convention as calibration_v2.make_targets)

def fraction_to_pixels(fx: float, fy: float, screen_w: int, screen_h: int) -> tuple[float, float]:
    """Screen fraction -> physical pixel (origin top-left, y down).
    Calibration saved labels as round(fraction * (size - 1)), so the inverse
    mapping must use (size - 1) too. Result is NOT clamped."""
    return fx * (screen_w - 1), fy * (screen_h - 1)


def clamp_to_screen(x: float, y: float, screen_w: int, screen_h: int) -> tuple[float, float, bool]:
    """Clamp a pixel position to the visible screen. Returns (x, y, was_clamped)."""
    cx = min(max(x, 0.0), screen_w - 1.0)
    cy = min(max(y, 0.0), screen_h - 1.0)
    return cx, cy, (cx != x or cy != y)


# Model wrapper

class GazePredictor:
    """Loads gaze_model_v2.pkl and predicts screen fractions from features.

    The saved pipeline already contains StandardScaler -> PolynomialFeatures
    -> StandardScaler -> Ridge, so NO extra preprocessing is applied here.
    """

    def __init__(self, model_path=DEFAULT_MODEL_PATH, bundle: dict | None = None):
        self.model_path = Path(model_path)
        self.warnings: list[str] = []
        if bundle is None:
            if not self.model_path.is_file():
                raise ModelLoadError(f"Model file not found: {self.model_path}")
            import joblib
            try:
                bundle = joblib.load(self.model_path)
            except Exception as exc:  # corrupt file or incompatible sklearn pickle
                raise ModelLoadError(f"Could not load {self.model_path.name}: {exc!r}") from exc
        self._validate(bundle)
        self.bundle = bundle
        self.pipeline = bundle["pipeline"]
        self.feature_names: list[str] = list(bundle["feature_names"])
        self.blink_threshold: float = float(bundle["blink_threshold"])
        self.calibration_screen = tuple(bundle["calibration_screen"])
        self.feature_ranges = self._load_training_ranges(bundle)

    def _load_training_ranges(self, b: dict) -> dict | None:
        """Min/max of each model feature in the training CSV. The CSV is used
        only if its MD5 equals the model's recorded trained_on_md5, so the
        ranges really belong to the data this model was fitted on."""
        csv_path = ef.PROJECT_DIR / str(b.get("trained_on", ""))
        if not b.get("trained_on") or not csv_path.is_file():
            self.warnings.append("Training CSV not found: out-of-range check disabled.")
            return None
        import hashlib
        if b.get("trained_on_md5") and hashlib.md5(csv_path.read_bytes()).hexdigest() != b["trained_on_md5"]:
            self.warnings.append("Training CSV differs from the one the model was fitted on: "
                                 "out-of-range check disabled.")
            return None
        import pandas as pd
        df = pd.read_csv(csv_path, usecols=self.feature_names)
        return {n: (float(df[n].min()), float(df[n].max())) for n in self.feature_names}

    def out_of_range(self, features: dict, margin: float = RANGE_MARGIN) -> list[str]:
        """Features lying outside [min - margin*range, max + margin*range] of the
        calibration data. The model has never seen such inputs, so its
        prediction is an extrapolation and may be unreliable (degree-2
        polynomials can grow very fast outside the training range)."""
        if not self.feature_ranges:
            return []
        out = []
        for n, (lo, hi) in self.feature_ranges.items():
            pad = margin * (hi - lo)
            v = features.get(n, math.nan)
            if not (lo - pad <= v <= hi + pad):
                out.append(n)
        return out

    def _validate(self, b: dict):
        missing = [k for k in REQUIRED_BUNDLE_KEYS if k not in b]
        if missing:
            raise ModelLoadError(f"Model bundle is missing keys: {missing}")
        names = list(b["feature_names"])
        if len(set(names)) != len(names):
            raise ModelLoadError("Duplicate feature names in model bundle")
        unknown = [n for n in names if n not in ef.ALL_FEATURE_NAMES]
        if unknown:
            raise ModelLoadError(f"Model expects features eye_features cannot produce: {unknown}")
        if b["feature_set_version"] != ef.FEATURE_SET_VERSION:
            raise ModelLoadError(
                f"Model was trained with feature set {b['feature_set_version']} but "
                f"eye_features.py is {ef.FEATURE_SET_VERSION}. Re-calibrate and retrain.")
        n_in = getattr(b["pipeline"], "n_features_in_", len(names))
        if n_in != len(names):
            raise ModelLoadError(f"Pipeline expects {n_in} inputs but bundle lists {len(names)} names")
        if not hasattr(b["pipeline"], "predict"):
            raise ModelLoadError("Bundle 'pipeline' has no predict()")
        if float(b["blink_threshold"]) != ef.BLINK_OPENNESS:
            self.warnings.append(
                f"Model was calibrated with blink threshold {b['blink_threshold']} but "
                f"eye_features default is {ef.BLINK_OPENNESS}; the MODEL's value is used.")
        try:
            import sklearn
            if b.get("sklearn_version") and b["sklearn_version"] != sklearn.__version__:
                self.warnings.append(f"Model pickled with scikit-learn {b['sklearn_version']}, "
                                     f"running {sklearn.__version__}.")
        except ImportError:
            pass

    def feature_vector(self, features: dict) -> np.ndarray:
        """Build the (1, n) input row in EXACTLY the saved feature order."""
        try:
            row = [float(features[n]) for n in self.feature_names]
        except KeyError as exc:
            raise NonFiniteFeatureError(f"missing feature {exc}") from exc
        vec = np.array([row], dtype=float)
        if not np.all(np.isfinite(vec)):
            bad = [n for n, v in zip(self.feature_names, row) if not math.isfinite(v)]
            raise NonFiniteFeatureError(f"non-finite features: {bad}")
        return vec

    def predict_fraction(self, features: dict) -> tuple[float, float]:
        """Return unclamped screen fractions (fx, fy)."""
        vec = self.feature_vector(features)
        try:
            pred = np.asarray(self.pipeline.predict(vec), dtype=float).reshape(-1)
        except Exception as exc:
            raise PredictionError(f"pipeline.predict failed: {exc!r}") from exc
        if pred.size != 2 or not np.all(np.isfinite(pred)):
            raise PredictionError(f"invalid prediction {pred!r}")
        return float(pred[0]), float(pred[1])


# Smoothing

class EMASmoother:
    """
    Exponential moving average on the pixel position:
        s_t = alpha * raw_t + (1 - alpha) * s_(t-1)
    alpha = 1 means no smoothing; smaller alpha = smoother but more lag. At
    about 30 fps the time constant is about 1/(alpha*30) s, e.g. 0.11 s at
    alpha = 0.3. The state is reset when tracking was lost for longer than
    reset_after_s, so the cursor does not slide in from an old position.
    When disabled, update() returns the raw value but keeps the state in
    sync, so enabling it again does not cause a jump.
    """

    def __init__(self, alpha: float = 0.3, enabled: bool = True, reset_after_s: float = 0.5):
        self.set_alpha(alpha)
        self.enabled = enabled
        self.reset_after_s = reset_after_s
        self.state: tuple[float, float] | None = None
        self.last_t: float | None = None

    def set_alpha(self, alpha: float):
        if not (0.0 < alpha <= 1.0):
            raise ValueError("alpha must be in (0, 1]")
        self.alpha = float(alpha)

    def reset(self):
        self.state, self.last_t = None, None

    def update(self, t: float, x: float, y: float) -> tuple[float, float]:
        stale = self.last_t is None or (t - self.last_t) > self.reset_after_s
        if self.state is None or stale or not self.enabled:
            self.state = (x, y)
        else:
            a = self.alpha
            self.state = (a * x + (1 - a) * self.state[0], a * y + (1 - a) * self.state[1])
        self.last_t = t
        return self.state


# Per-frame tracking logic

@dataclass
class GazeSample:
    t: float                       # perf_counter() when the frame was captured
    status: str                    # "tracking" or the reason there is no prediction
    valid: bool                    # True only if a NEW prediction was made on this frame
    raw_fx: float = math.nan       # unclamped screen fractions
    raw_fy: float = math.nan
    raw_x_px: float = math.nan     # unclamped pixels
    raw_y_px: float = math.nan
    smooth_x_px: float = math.nan  # unclamped smoothed pixels
    smooth_y_px: float = math.nan
    display_x_px: float = math.nan # clamped position to draw (nan = draw nothing)
    display_y_px: float = math.nan
    clamped: bool = False
    stale: bool = False            # display shows the LAST valid point (held), not a new one
    out_of_range: str = ""         # model features outside the calibration range (comma list)
    smoothing_enabled: bool = True
    alpha: float = math.nan
    latency_ms: float = math.nan   # frame captured -> prediction ready
    model_ms: float = math.nan     # pipeline.predict only
    features: dict = field(default_factory=dict)


class GazeTracker:
    """Turns FeatureResults into GazeSamples. Pure logic, no camera or GUI.

    Invalid frames (no face, missing iris, blink, non-finite, model error)
    NEVER produce a new prediction. For hold_s seconds after the last valid
    frame, the last position is still reported but marked stale=True, so a
    blink does not make the marker vanish. After that nothing is displayed.
    """

    def __init__(self, predictor: GazePredictor, screen_w: int, screen_h: int,
                 smoother: EMASmoother | None = None, hold_s: float = 0.3):
        self.predictor = predictor
        self.screen_w, self.screen_h = int(screen_w), int(screen_h)
        self.smoother = smoother or EMASmoother()
        self.hold_s = hold_s
        self._last_display: tuple[float, float] | None = None
        self._last_valid_t: float | None = None

    def _no_prediction(self, t, status, latency_ms) -> GazeSample:
        s = GazeSample(t=t, status=status, valid=False, latency_ms=latency_ms,
                       smoothing_enabled=self.smoother.enabled, alpha=self.smoother.alpha)
        if self._last_display and self._last_valid_t is not None and t - self._last_valid_t <= self.hold_s:
            s.display_x_px, s.display_y_px = self._last_display
            s.stale = True
        return s

    def step(self, result: ef.FeatureResult, t_frame: float, latency_ms: float = math.nan) -> GazeSample:
        if not result.valid:
            return self._no_prediction(t_frame, result.reason.split(":")[0], latency_ms)
        t0 = time.perf_counter()
        try:
            fx, fy = self.predictor.predict_fraction(result.features)
        except NonFiniteFeatureError:
            return self._no_prediction(t_frame, "non_finite", latency_ms)
        except Exception:
            return self._no_prediction(t_frame, "model_error", latency_ms)
        model_ms = (time.perf_counter() - t0) * 1000

        rx, ry = fraction_to_pixels(fx, fy, self.screen_w, self.screen_h)
        # Limit what goes INTO the smoother, so one wild extrapolated prediction
        # cannot drag the displayed point for many frames. Raw stays unclamped.
        m = SMOOTH_INPUT_MARGIN
        lim_x = min(max(rx, -m * (self.screen_w - 1)), (1 + m) * (self.screen_w - 1))
        lim_y = min(max(ry, -m * (self.screen_h - 1)), (1 + m) * (self.screen_h - 1))
        sx, sy = self.smoother.update(t_frame, lim_x, lim_y)
        shown = (sx, sy) if self.smoother.enabled else (rx, ry)
        dx, dy, clamped = clamp_to_screen(shown[0], shown[1], self.screen_w, self.screen_h)
        self._last_display, self._last_valid_t = (dx, dy), t_frame
        return GazeSample(
            t=t_frame, status=STATUS_TRACKING, valid=True, raw_fx=fx, raw_fy=fy,
            raw_x_px=rx, raw_y_px=ry, smooth_x_px=sx, smooth_y_px=sy,
            display_x_px=dx, display_y_px=dy, clamped=clamped,
            out_of_range=",".join(self.predictor.out_of_range(result.features)),
            smoothing_enabled=self.smoother.enabled, alpha=self.smoother.alpha,
            latency_ms=latency_ms, model_ms=model_ms,
            features={n: result.features[n] for n in self.predictor.feature_names})


# Logging

class GazeLogger:
    """Writes one CSV row per processed frame."""

    BASE_COLUMNS = ["time_s", "frame", "status", "valid", "stale", "raw_fx", "raw_fy",
                    "raw_x_px", "raw_y_px", "smooth_x_px", "smooth_y_px", "display_x_px",
                    "display_y_px", "clamped", "out_of_range", "smoothing_enabled", "alpha", "fps",
                    "latency_ms", "model_ms"]

    def __init__(self, path: Path, feature_names, extra_columns=()):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.feature_names = list(feature_names)
        self.extra_columns = list(extra_columns)
        self.columns = self.BASE_COLUMNS + self.extra_columns + self.feature_names
        self._fh = open(self.path, "w", newline="", encoding="utf-8")
        self._w = csv.DictWriter(self._fh, fieldnames=self.columns)
        self._w.writeheader()
        self.t0: float | None = None
        self.n = 0

    def write(self, sample: GazeSample, frame: int, fps: float, extra: dict | None = None):
        if self.t0 is None:
            self.t0 = sample.t
        d = asdict(sample)
        row = {k: d.get(k) for k in self.BASE_COLUMNS if k in d}
        row.update(time_s=round(sample.t - self.t0, 4), frame=frame, fps=round(fps, 2))
        row.update(extra or {})
        for n in self.feature_names:
            row[n] = sample.features.get(n, math.nan)
        self._w.writerow(row)
        self.n += 1
        if self.n % 30 == 0:
            self._fh.flush()

    def close(self):
        if not self._fh.closed:
            self._fh.close()


class FpsMeter:
    """Frame rate from an exponential average of frame intervals."""

    def __init__(self, smoothing: float = 0.1):
        self.k, self.dt, self.last = smoothing, None, None

    def tick(self, t: float) -> float:
        if self.last is not None:
            d = t - self.last
            self.dt = d if self.dt is None else (1 - self.k) * self.dt + self.k * d
        self.last = t
        return 1.0 / self.dt if self.dt else 0.0


def summarise_log(df) -> dict:
    """Summary statistics of a tracking log DataFrame (used by both modes)."""
    import pandas as pd  # noqa: F401
    n = len(df)
    valid = df[df.valid.astype(bool)]
    out = {
        "frames": int(n),
        "valid_frames": int(len(valid)),
        "valid_fraction": float(len(valid) / n) if n else 0.0,
        "status_counts": {k: int(v) for k, v in df.status.value_counts().items()},
        "duration_s": float(df.time_s.max() - df.time_s.min()) if n else 0.0,
    }
    if n > 1:
        out["mean_fps"] = float((n - 1) / max(out["duration_s"], 1e-9))
    lat = df.latency_ms.dropna()
    if len(lat):
        out.update(latency_ms_median=float(lat.median()), latency_ms_p95=float(lat.quantile(0.95)),
                   latency_ms_max=float(lat.max()))
    mdl = df.model_ms.dropna()
    if len(mdl):
        out["model_ms_median"] = float(mdl.median())
    if len(valid):
        out["clamped_fraction_of_valid"] = float(valid.clamped.astype(bool).mean())
        if "out_of_range" in valid:
            oor = valid.out_of_range.fillna("").astype(str)
            out["out_of_range_fraction_of_valid"] = float((oor != "").mean())
            counts: dict = {}
            for s in oor[oor != ""]:
                for n in s.split(","):
                    counts[n] = counts.get(n, 0) + 1
            out["out_of_range_feature_counts"] = counts
    return out
