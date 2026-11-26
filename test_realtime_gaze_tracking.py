"""
test_realtime_gaze_tracking.py
==============================

Automated tests for Phase 6 (standard-library unittest, no extra packages).

    python -m unittest -v test_realtime_gaze_tracking

The live webcam test is opt-in because it opens the camera:

    set GAZE_TEST_WEBCAM=1   (PowerShell: $env:GAZE_TEST_WEBCAM=1)
    python -m unittest -v test_realtime_gaze_tracking
"""

import hashlib
import json
import math
import os
import random
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd

import eye_features as ef
import gaze_runtime as gr
from test_eye_features import _make_landmarks

PROJECT = ef.PROJECT_DIR
EXPECTED_FEATURES = ["r_h_ratio", "r_v_axis", "r_v_lid", "r_openness",
                     "l_h_ratio", "l_v_axis", "l_v_lid", "l_openness"]
W, H = 1920, 1080
PROTECTED = {  # MD5 at the start of Phase 6; these files must never change
    "calibration_data.csv": "8bc65105829f172163171a2aecd31e29",
    "calibration_data_v2.csv": "eca61772ca079dd7392d6b32e8037971",
    "gaze_model.pkl": "f67d0a7130297433a06d19b2379f7103",
    "phase5_results/gaze_model_v2.pkl": "7da6b62665e4d67e8c28f87450109d55",
}

_PREDICTOR = None


def predictor():
    global _PREDICTOR
    if _PREDICTOR is None:
        _PREDICTOR = gr.GazePredictor()
    return _PREDICTOR


def valid_result(**overrides):
    """A FeatureResult built from the first calibration sample (all 26 features)."""
    row = pd.read_csv(PROJECT / "calibration_data_v2.csv").iloc[0]
    feats = {n: float(row[n]) for n in ef.ALL_FEATURE_NAMES}
    feats.update(overrides)
    return ef.FeatureResult(True, "ok", feats)


class _FakePipe:
    def __init__(self, out=None, exc=None):
        self.out, self.exc, self.n_features_in_ = out, exc, 8

    def predict(self, X):
        if self.exc:
            raise self.exc
        return np.array([self.out])


def fake_bundle(**kw):
    b = {"pipeline": _FakePipe(out=[0.5, 0.5]), "feature_names": list(EXPECTED_FEATURES),
         "feature_set_version": ef.FEATURE_SET_VERSION, "blink_threshold": ef.BLINK_OPENNESS,
         "calibration_screen": [W, H], "output": "fractions"}
    b.update(kw)
    return b


# 1. Model loading and feature order

class TestModelLoading(unittest.TestCase):
    def test_bundle_loads_with_expected_features(self):
        p = predictor()
        self.assertEqual(p.feature_names, EXPECTED_FEATURES)
        self.assertTrue(set(p.feature_names) <= set(ef.ALL_FEATURE_NAMES))
        self.assertEqual(p.pipeline.n_features_in_, 8)
        self.assertEqual([n for n, _ in p.pipeline.steps], ["scale", "poly", "scale_poly", "model"])
        self.assertEqual(p.blink_threshold, ef.BLINK_OPENNESS)
        self.assertEqual(p.calibration_screen, (W, H))
        self.assertEqual(p.warnings, [], p.warnings)

    def test_config_json_matches_bundle_order(self):
        cfg = json.loads((PROJECT / "phase5_results/gaze_model_v2_config.json").read_text())
        self.assertEqual(cfg["feature_names"], predictor().feature_names)

    def test_missing_model_file(self):
        with self.assertRaises(gr.ModelLoadError):
            gr.GazePredictor(PROJECT / "does_not_exist.pkl")

    def test_incompatible_bundles_rejected(self):
        for bad in (fake_bundle(feature_set_version="v1.0"),
                    fake_bundle(feature_names=EXPECTED_FEATURES[:7] + ["iris_magic"]),
                    fake_bundle(feature_names=EXPECTED_FEATURES[:7] + ["r_h_ratio"]),
                    {k: v for k, v in fake_bundle().items() if k != "blink_threshold"}):
            with self.assertRaises(gr.ModelLoadError):
                gr.GazePredictor(bundle=bad)


# 2. Prediction on real calibration samples

class TestPredictionOnCalibrationData(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.df = pd.read_csv(PROJECT / "calibration_data_v2.csv")
        cls.p = predictor()

    def test_matches_pipeline_directly(self):
        direct = self.p.pipeline.predict(self.df[EXPECTED_FEATURES].to_numpy(float))
        via = np.array([self.p.predict_fraction(r[ef.ALL_FEATURE_NAMES].to_dict())
                        for _, r in self.df.iterrows()])
        np.testing.assert_allclose(via, direct, rtol=0, atol=1e-12)

    def test_in_sample_error_is_plausible(self):
        # Training data the final model was fitted on: a SANITY check only,
        # NOT an accuracy claim (in-sample error is optimistic).
        pred = self.p.pipeline.predict(self.df[EXPECTED_FEATURES].to_numpy(float))
        px = np.column_stack(gr.fraction_to_pixels(pred[:, 0], pred[:, 1], W, H))
        err = np.hypot(*(px - self.df[["target_x_px", "target_y_px"]].to_numpy()).T)
        print(f"\n    in-sample mean error on 270 calibration samples: {err.mean():.1f} px")
        self.assertLess(err.mean(), 100)

    def test_dict_key_order_irrelevant_but_vector_order_matters(self):
        row = self.df.iloc[42][ef.ALL_FEATURE_NAMES].to_dict()
        keys = list(row)
        random.Random(0).shuffle(keys)
        shuffled = {k: row[k] for k in keys}
        self.assertEqual(self.p.predict_fraction(row), self.p.predict_fraction(shuffled))
        # Feeding the SAME values in a wrong column order gives a different answer,
        # which is why feature_vector() always follows bundle["feature_names"].
        right = self.p.feature_vector(row)
        wrong = right[:, ::-1]
        self.assertFalse(np.allclose(self.p.pipeline.predict(right), self.p.pipeline.predict(wrong)))

    def test_extra_features_are_ignored(self):
        row = self.df.iloc[7][ef.ALL_FEATURE_NAMES].to_dict()
        only8 = {k: row[k] for k in EXPECTED_FEATURES}
        self.assertEqual(self.p.predict_fraction(row), self.p.predict_fraction(only8))


# 3. Coordinates

class TestCoordinates(unittest.TestCase):
    def test_fraction_to_pixels(self):
        self.assertEqual(gr.fraction_to_pixels(0, 0, W, H), (0, 0))
        self.assertEqual(gr.fraction_to_pixels(1, 1, W, H), (W - 1, H - 1))
        self.assertEqual(gr.fraction_to_pixels(0.5, 0.5, W, H), ((W - 1) / 2, (H - 1) / 2))

    def test_same_convention_as_calibration_labels(self):
        df = pd.read_csv(PROJECT / "calibration_data_v2.csv")
        x, y = gr.fraction_to_pixels(df.target_x_norm, df.target_y_norm, W, H)
        self.assertTrue((np.round(x) == df.target_x_px).all() and (np.round(y) == df.target_y_px).all())

    def test_clamp(self):
        self.assertEqual(gr.clamp_to_screen(-50, 2000, W, H), (0, H - 1, True))
        self.assertEqual(gr.clamp_to_screen(100, 200, W, H), (100, 200, False))

    def test_tracker_clamps_display_but_keeps_raw(self):
        p = gr.GazePredictor(bundle=fake_bundle(pipeline=_FakePipe(out=[1.2, -0.1])))
        s = gr.GazeTracker(p, W, H, gr.EMASmoother(enabled=False)).step(valid_result(), 0.0)
        self.assertTrue(s.valid and s.clamped)
        self.assertAlmostEqual(s.raw_x_px, 1.2 * (W - 1))
        self.assertAlmostEqual(s.raw_y_px, -0.1 * (H - 1))
        self.assertEqual((s.display_x_px, s.display_y_px), (W - 1, 0))


# 4. Invalid-frame handling

class TestInvalidHandling(unittest.TestCase):
    def setUp(self):
        self.tracker = gr.GazeTracker(predictor(), W, H, gr.EMASmoother(alpha=0.3), hold_s=0.3)

    def test_missing_face(self):
        s = self.tracker.step(ef.FeatureResult(False, "no_face"), 0.0)
        self.assertEqual(s.status, "no_face")
        self.assertFalse(s.valid)
        self.assertTrue(math.isnan(s.raw_x_px) and math.isnan(s.display_x_px))

    def test_missing_face_from_extractor(self):
        r = ef.extract_features([], 1280, 720)
        self.assertEqual(self.tracker.step(r, 0.0).status, "no_face")

    def test_missing_iris_landmarks(self):
        r = ef.extract_features(_make_landmarks(1280, 720, n_points=468), 1280, 720)
        s = self.tracker.step(r, 0.0)
        self.assertEqual(s.status, "no_iris_landmarks")
        self.assertFalse(s.valid)

    def test_blink_gives_no_new_prediction(self):
        shapes = [SimpleNamespace(category_name=n, score=0.1) for n in ef.GAZE_BLENDSHAPES]
        first = self.tracker.step(valid_result(), 0.0)
        state_before = self.tracker.smoother.state
        blink = ef.extract_features(_make_landmarks(1280, 720, lid_gap=2), 1280, 720,
                                    transform_matrix=np.eye(4), blendshapes=shapes)
        self.assertEqual(blink.reason, "blink")  # uses eye_features' threshold (0.12)
        s = self.tracker.step(blink, 0.1)
        self.assertEqual(s.status, "blink")
        self.assertFalse(s.valid)
        self.assertTrue(math.isnan(s.raw_x_px))
        self.assertTrue(s.stale)  # last point held, clearly marked as old
        self.assertEqual((s.display_x_px, s.display_y_px), (first.display_x_px, first.display_y_px))
        self.assertEqual(self.tracker.smoother.state, state_before)

    def test_hold_expires(self):
        self.tracker.step(valid_result(), 0.0)
        self.assertTrue(self.tracker.step(ef.FeatureResult(False, "no_face"), 0.2).stale)
        late = self.tracker.step(ef.FeatureResult(False, "no_face"), 0.5)
        self.assertFalse(late.stale)
        self.assertTrue(math.isnan(late.display_x_px))

    def test_non_finite_feature(self):
        for bad in (float("nan"), float("inf")):
            s = self.tracker.step(valid_result(r_h_ratio=bad), 0.0)
            self.assertEqual(s.status, "non_finite")
            self.assertFalse(s.valid)

    def test_non_finite_reason_from_extractor(self):
        lm = _make_landmarks(1280, 720)
        r = ef.extract_features(lm, 1280, 720, transform_matrix=None)  # head pose missing
        self.assertEqual(self.tracker.step(r, 0.0).status, "non_finite")

    def test_model_errors(self):
        for pipe in (_FakePipe(exc=ValueError("boom")), _FakePipe(out=[float("nan"), 0.5])):
            p = gr.GazePredictor(bundle=fake_bundle(pipeline=pipe))
            s = gr.GazeTracker(p, W, H).step(valid_result(), 0.0)
            self.assertEqual(s.status, "model_error")
            self.assertFalse(s.valid)

    def test_camera_error_status(self):
        self.assertEqual(self.tracker.step(ef.FeatureResult(False, "camera_error"), 0.0).status,
                         "camera_error")

    def test_synthetic_valid_face_end_to_end(self):
        shapes = [SimpleNamespace(category_name=n, score=0.1) for n in ef.GAZE_BLENDSHAPES]
        r = ef.extract_features(_make_landmarks(1280, 720, iris_offset=(2, 1)), 1280, 720,
                                transform_matrix=np.eye(4), blendshapes=shapes)
        s = self.tracker.step(r, 0.0)
        self.assertTrue(s.valid, s.status)
        self.assertTrue(math.isfinite(s.raw_x_px) and math.isfinite(s.raw_y_px))
        self.assertEqual(list(s.features), EXPECTED_FEATURES)


class TestRangeValidation(unittest.TestCase):
    def test_ranges_loaded_from_verified_training_csv(self):
        p = predictor()
        self.assertEqual(list(p.feature_ranges), EXPECTED_FEATURES)
        df = pd.read_csv(PROJECT / "calibration_data_v2.csv")
        self.assertEqual(p.feature_ranges["r_openness"], (df.r_openness.min(), df.r_openness.max()))

    def test_calibration_samples_are_in_range(self):
        df = pd.read_csv(PROJECT / "calibration_data_v2.csv")
        self.assertTrue(all(predictor().out_of_range(r.to_dict()) == [] for _, r in df.iterrows()))

    def test_out_of_range_flagged_but_still_predicted(self):
        lo, hi = predictor().feature_ranges["r_openness"]
        s = gr.GazeTracker(predictor(), W, H).step(valid_result(r_openness=hi + 0.5 * (hi - lo)), 0.0)
        self.assertTrue(s.valid)
        self.assertEqual(s.out_of_range, "r_openness")

    def test_wild_prediction_cannot_drag_smoother(self):
        p = gr.GazePredictor(bundle=fake_bundle(pipeline=_FakePipe(out=[0.5, 0.5])))
        tr = gr.GazeTracker(p, W, H, gr.EMASmoother(alpha=0.3))
        tr.step(valid_result(), 0.0)
        p.pipeline.out = [0.5, -9.0]                     # like the -8.96 seen live
        s = tr.step(valid_result(), 0.03)
        self.assertAlmostEqual(s.raw_y_px, -9.0 * (H - 1))  # raw kept unclamped
        expected = 0.3 * (-gr.SMOOTH_INPUT_MARGIN * (H - 1)) + 0.7 * (0.5 * (H - 1))
        self.assertAlmostEqual(s.smooth_y_px, expected)


# 5. Smoothing

class TestSmoothing(unittest.TestCase):
    def test_alpha_one_is_raw(self):
        sm = gr.EMASmoother(alpha=1.0)
        for i, x in enumerate([10, 500, 30]):
            self.assertEqual(sm.update(i * 0.03, x, x), (x, x))

    def test_ema_formula(self):
        sm = gr.EMASmoother(alpha=0.3)
        self.assertEqual(sm.update(0.0, 100, 200), (100, 200))
        x, y = sm.update(0.03, 200, 400)
        self.assertAlmostEqual(x, 0.3 * 200 + 0.7 * 100)
        self.assertAlmostEqual(y, 0.3 * 400 + 0.7 * 200)

    def test_step_response(self):
        sm = gr.EMASmoother(alpha=0.3)
        sm.update(0.0, 0, 0)
        for i in range(1, 11):
            x, _ = sm.update(i * 0.033, 1000, 0)
        self.assertAlmostEqual(x, 1000 * (1 - 0.7 ** 10), places=6)

    def test_reset_after_gap(self):
        sm = gr.EMASmoother(alpha=0.3, reset_after_s=0.5)
        sm.update(0.0, 0, 0)
        self.assertEqual(sm.update(1.0, 900, 900), (900, 900))

    def test_disable_and_reenable_without_jump(self):
        sm = gr.EMASmoother(alpha=0.3)
        sm.update(0.0, 0, 0)
        sm.enabled = False
        self.assertEqual(sm.update(0.03, 800, 0), (800, 0))
        sm.enabled = True
        x, _ = sm.update(0.06, 800, 0)
        self.assertAlmostEqual(x, 800)

    def test_invalid_alpha(self):
        for a in (0, -0.1, 1.5):
            with self.assertRaises(ValueError):
                gr.EMASmoother(alpha=a)

    def test_reduces_jitter(self):
        rng = np.random.default_rng(0)
        raw = 960 + rng.normal(0, 40, 300)
        sm = gr.EMASmoother(alpha=0.3)
        out = np.array([sm.update(i / 30, x, 0)[0] for i, x in enumerate(raw)])
        print(f"\n    jitter std raw {raw[30:].std():.1f} px -> smoothed {out[30:].std():.1f} px")
        self.assertLess(out[30:].std(), raw[30:].std() * 0.6)

    def test_tracker_keeps_raw_and_displays_smoothed(self):
        p = gr.GazePredictor(bundle=fake_bundle(pipeline=_FakePipe(out=[0.2, 0.2])))
        tr = gr.GazeTracker(p, W, H, gr.EMASmoother(alpha=0.5))
        tr.step(valid_result(), 0.0)
        p.pipeline.out = [0.8, 0.2]
        s = tr.step(valid_result(), 0.03)
        self.assertAlmostEqual(s.raw_x_px, 0.8 * (W - 1))
        self.assertAlmostEqual(s.display_x_px, 0.5 * (W - 1))


# 6. Logging and evaluation analysis

class TestLoggingAndEvaluation(unittest.TestCase):
    def test_logger_and_summary(self):
        tr = gr.GazeTracker(predictor(), W, H)
        with tempfile.TemporaryDirectory() as d:
            lg = gr.GazeLogger(Path(d) / "log.csv", EXPECTED_FEATURES)
            for i in range(10):
                r = valid_result() if i % 3 else ef.FeatureResult(False, "blink")
                s = tr.step(r, i / 30)
                s.latency_ms = 20.0
                lg.write(s, i, 30.0)
            lg.close()
            df = pd.read_csv(Path(d) / "log.csv")
            self.assertEqual(len(df), 10)
            for c in ("raw_x_px", "smooth_x_px", "status", "fps", "latency_ms", "time_s"):
                self.assertIn(c, df.columns)
            summ = gr.summarise_log(df)
            self.assertEqual(summ["status_counts"]["blink"], 4)
            self.assertEqual(summ["valid_frames"], 6)

    def test_eval_targets(self):
        import calibration_v2
        import realtime_gaze_tracking as rgt
        t = rgt.make_eval_targets(W, H)
        cal = {(c["x_px"], c["y_px"]) for c in calibration_v2.make_targets(W, H)}
        self.assertEqual(len(t), 13)
        self.assertEqual({(x["x_px"], x["y_px"]) for x in t if x["type"] == "calibrated"}, cal)
        self.assertTrue(all((x["x_px"], x["y_px"]) not in cal for x in t if x["type"] == "novel"))

    def test_evaluation_math(self):
        import realtime_gaze_tracking as rgt
        rows = []
        for v, (tx, ty) in enumerate([(192, 108), (1343, 755)], start=1):
            for k in range(10):
                rows.append({"phase": "collect", "valid": True, "status": "tracking", "visit_id": v,
                             "target_id": v, "target_type": "calibrated" if v == 1 else "novel",
                             "target_x_px": tx, "target_y_px": ty,
                             "raw_x_px": tx + 30, "raw_y_px": ty + 40,
                             "smooth_x_px": tx + 30, "smooth_y_px": ty + 40})
        rows.append({**rows[0], "phase": "settle", "raw_x_px": 9999})  # must be ignored
        with tempfile.TemporaryDirectory() as d:
            log = Path(d) / "tracking_log.csv"
            pd.DataFrame(rows).to_csv(log, index=False)
            res = rgt.analyse_evaluation(log, W, H, Path(d))
            self.assertAlmostEqual(res["raw"]["all"]["euclid_mean_px"], 50.0)
            self.assertAlmostEqual(res["raw"]["all"]["mae_x_px"], 30.0)
            self.assertAlmostEqual(res["raw"]["all"]["mae_y_px"], 40.0)
            self.assertAlmostEqual(res["raw"]["jitter_rms_px_median_over_visits"], 0.0)
            self.assertEqual(res["collect_frames"], 20)
            self.assertTrue((Path(d) / "evaluation_report.md").exists())


# 7. Protected files and opt-in webcam test

class TestProtectedFiles(unittest.TestCase):
    def test_phase1_to_5_artifacts_unchanged(self):
        for rel, md5 in PROTECTED.items():
            self.assertEqual(hashlib.md5((PROJECT / rel).read_bytes()).hexdigest(), md5, rel)


@unittest.skipUnless(os.environ.get("GAZE_TEST_WEBCAM") == "1", "set GAZE_TEST_WEBCAM=1 to run")
class TestWebcam(unittest.TestCase):
    def test_camera_frames_through_pipeline(self):
        cap = ef.open_camera(0)
        try:
            tr = gr.GazeTracker(predictor(), W, H)
            statuses = []
            with ef.FaceFeatureProcessor(blink_threshold=predictor().blink_threshold) as proc:
                for _ in range(30):
                    ok, frame = cap.read()
                    self.assertTrue(ok and frame is not None)
                    statuses.append(tr.step(proc.process(frame), 0.0).status)
            print(f"\n    frame {frame.shape[1]}x{frame.shape[0]}, statuses: "
                  f"{pd.Series(statuses).value_counts().to_dict()}")
        finally:
            cap.release()


@unittest.skipUnless(os.environ.get("GAZE_TEST_GUI") == "1", "set GAZE_TEST_GUI=1 to run")
class TestOverlayGUI(unittest.TestCase):
    """Opens the real overlay for about 1 s, draws the marker at a known physical
    pixel and reads the screen back, to check DPI-correct placement,
    transparency and click-through."""

    def test_overlay_draws_at_physical_pixel(self):
        import tkinter as tk
        from PIL import ImageGrab
        import screen_utils
        import realtime_gaze_tracking as rgt
        screen_utils.enable_dpi_awareness()
        sw, sh = screen_utils.get_screen_size()
        root = tk.Tk()
        root.withdraw()
        try:
            ov = rgt.GazeOverlay(root, sw, sh)
            s = gr.GazeSample(t=0.0, status="tracking", valid=True,
                              display_x_px=sw * 0.25, display_y_px=sh * 0.3)
            ov.update(s, show_raw=False)
            for _ in range(20):
                root.update()
            import time as _t
            _t.sleep(0.3)
            root.update()
            x, y = int(sw * 0.25), int(sh * 0.3)
            centre = ImageGrab.grab(bbox=(x, y, x + 1, y + 1)).getpixel((0, 0))[:3]
            far = ImageGrab.grab(bbox=(x + 200, y + 200, x + 201, y + 201)).getpixel((0, 0))[:3]
            print(f"\n    screen {sw}x{sh}; pixel at marker {centre}; pixel 200 px away {far}; "
                  f"click-through={ov.click_through}")
            self.assertEqual(centre, (0x2a, 0x78, 0xd6))       # marker colour at the exact pixel
            self.assertNotEqual(far, (255, 0, 255))             # key colour is transparent
            self.assertTrue(ov.click_through)
        finally:
            root.destroy()


if __name__ == "__main__":
    unittest.main(verbosity=2)
