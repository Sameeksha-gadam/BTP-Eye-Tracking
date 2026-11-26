"""
phase7_instrumentation.py
=========================

Phase 7 - Change A: EXTRA LOGGING ONLY. Predictions are not changed.

This runs the UNCHANGED Phase 6 program (realtime_gaze_tracking.main) with
three instrumented classes swapped in for the duration of the run:

  InstrumentedFeatureProcessor  = eye_features.FaceFeatureProcessor
                                  + remembers the camera frame size
  InstrumentedTracker           = gaze_runtime.GazeTracker
                                  + head pose / face position from the SAME
                                    FeatureResult, + calibration_v2.MotionMonitor
                                    speeds and the calibration_v2.check_sample
                                    verdict, using the thresholds stored in
                                    calibration_data_v2_meta.json
  InstrumentedLogger            = gaze_runtime.GazeLogger
                                  + the extra columns (EXTRA_COLUMNS)

Because the Phase 6 code is executed as is, the evaluation procedure
(targets, order, timings, prediction, smoothing) is identical. No Phase 1-6
file is edited. Output goes to phase7_results/change_a/<mode>_<timestamp>/.

Usage (same arguments as realtime_gaze_tracking.py):
    python phase7_instrumentation.py --mode evaluate --seed 1794580128
    python phase7_instrumentation.py --selftest-webcam 10
    python phase7_instrumentation.py               (track mode, overlay)
"""

from __future__ import annotations

import contextlib
import json
import math
import sys
from pathlib import Path

import eye_features as ef
import gaze_runtime as gr
from calibration_v2 import MotionMonitor, Settings, check_sample

OUT_DIR = ef.PROJECT_DIR / "phase7_results" / "change_a"
CAL_META = ef.PROJECT_DIR / "calibration_data_v2_meta.json"

HEAD_COLUMNS = ["head_yaw", "head_pitch", "head_roll", "face_x", "face_y", "face_scale"]
MOTION_COLUMNS = ["face_speed", "head_speed", "eye_speed"]
EXTRA_COLUMNS = HEAD_COLUMNS + MOTION_COLUMNS + ["motion_verdict", "steady", "frame_w", "frame_h"]


def calibration_motion_settings(meta_path: Path = CAL_META) -> Settings:
    """The motion thresholds ACTUALLY used for calibration_data_v2.csv."""
    s = json.loads(Path(meta_path).read_text(encoding="utf-8"))["settings"]
    return Settings(max_face_speed=float(s["max_face_speed"]),
                    max_head_speed=float(s["max_head_speed"]),
                    max_eye_speed=float(s["max_eye_speed"]))


class InstrumentedFeatureProcessor(ef.FaceFeatureProcessor):
    """Identical processing; additionally stores the frame size on the result
    (MotionMonitor needs it to express face_y in inter-eye distances)."""

    def process(self, frame_bgr):
        result = super().process(frame_bgr)
        if frame_bgr is not None and getattr(frame_bgr, "size", 0):
            result.frame_size = (int(frame_bgr.shape[1]), int(frame_bgr.shape[0]))
        return result


class InstrumentedTracker(gr.GazeTracker):
    """GazeTracker whose predictions are untouched; each sample also gets a
    `p7` dict with head pose, face position and motion measurements."""

    def __init__(self, *args, motion_settings: Settings | None = None, **kwargs):
        super().__init__(*args, **kwargs)
        self.motion = MotionMonitor()                 # same defaults as calibration
        self.motion_settings = motion_settings or calibration_motion_settings()

    def step(self, result: ef.FeatureResult, t_frame: float, latency_ms: float = math.nan):
        sample = super().step(result, t_frame, latency_ms)
        fw, fh = getattr(result, "frame_size", (None, None))
        speeds = None
        if fw and fh:
            # Updated on EVERY frame, exactly as in calibration_v2.run_calibration
            speeds = self.motion.update(t_frame, result, fw, fh)
        verdict = check_sample(result, speeds, self.motion_settings)
        # Head pose/position are logged whenever the extractor computed them,
        # including rejected frames such as blinks (status/valid still mark
        # those frames as unusable for gaze). No face -> no values -> NaN.
        feats = result.features or {}
        sample.p7 = {
            **{c: float(feats.get(c, math.nan)) for c in HEAD_COLUMNS},
            **{c: (speeds[c] if speeds else math.nan) for c in MOTION_COLUMNS},
            "motion_verdict": verdict,
            "steady": verdict == "ok",
            "frame_w": fw if fw else math.nan,
            "frame_h": fh if fh else math.nan,
        }
        return sample


class InstrumentedLogger(gr.GazeLogger):
    """Phase 6 columns unchanged and in the same order, plus EXTRA_COLUMNS."""

    def __init__(self, path, feature_names, extra_columns=()):
        super().__init__(path, feature_names, list(extra_columns) + EXTRA_COLUMNS)

    def write(self, sample, frame, fps, extra=None):
        merged = dict(extra or {})
        p7 = getattr(sample, "p7", None) or {}
        for c in EXTRA_COLUMNS:
            merged[c] = p7.get(c, math.nan)
        super().write(sample, frame, fps, merged)


@contextlib.contextmanager
def instrumented(rgt_module=None, results_dir: Path = OUT_DIR):
    """Temporarily swap the instrumented classes into the Phase 6 program.
    Everything is restored on exit, even after an error."""
    import realtime_gaze_tracking as rgt
    rgt = rgt_module or rgt
    saved = {(ef, "FaceFeatureProcessor"): ef.FaceFeatureProcessor,
             (rgt, "GazeTracker"): rgt.GazeTracker,
             (rgt, "GazeLogger"): rgt.GazeLogger,
             (rgt, "RESULTS_DIR"): rgt.RESULTS_DIR}
    try:
        ef.FaceFeatureProcessor = InstrumentedFeatureProcessor
        rgt.GazeTracker = InstrumentedTracker
        rgt.GazeLogger = InstrumentedLogger
        rgt.RESULTS_DIR = Path(results_dir)
        Path(results_dir).mkdir(parents=True, exist_ok=True)
        yield rgt
    finally:
        for (mod, name), obj in saved.items():
            setattr(mod, name, obj)


def latest_session(results_dir: Path, prefix: str) -> Path | None:
    dirs = sorted(Path(results_dir).glob(f"{prefix}_*"))
    return dirs[-1] if dirs else None


def main(argv=None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    with instrumented() as rgt:
        code = rgt.main(argv)
    # After an evaluation, add the Change A analysis (all frames vs steady frames).
    if "--mode" in argv and argv[argv.index("--mode") + 1] == "evaluate":
        session = latest_session(OUT_DIR, "evaluate")
        if session and (session / "tracking_log.csv").exists():
            import phase7_change_a_analysis as an
            an.analyse(session / "tracking_log.csv", session)
    return code


if __name__ == "__main__":
    sys.exit(main())
