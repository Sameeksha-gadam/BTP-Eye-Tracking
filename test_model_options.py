"""Tests for the experimental --model-type option (model_options.py, eye_tracker_app.py).
Hardware-free. Temporary sessions created by the tests are removed again; existing sessions
and models are only read (their md5 is checked before and after).

    python -m unittest -v test_model_options
"""
import hashlib
import json
import shutil
import unittest
from pathlib import Path
from unittest import mock

import joblib
import numpy as np
import pandas as pd

import eye_features as ef
import eye_tracker_app as app
import gaze_runtime as gr
import model_options as mo
import phase7_change_b as cb

P = ef.PROJECT_DIR
REAL = app.SESSIONS_DIR / "session_20261123_160013_p1"     # read-only source of a real 4-round calibration
F = ["r_h_ratio", "r_v_axis", "r_v_lid", "r_openness", "l_h_ratio", "l_v_axis", "l_v_lid", "l_openness"]


def md5(p):
    return hashlib.md5(Path(p).read_bytes()).hexdigest()


class Base(unittest.TestCase):
    def setUp(self):
        self.before = set(app.SESSIONS_DIR.glob("session_*"))
        self.protected = {p: md5(p) for p in REAL.glob("*") if p.is_file()}

    def tearDown(self):
        for d in set(app.SESSIONS_DIR.glob("session_*")) - self.before:
            shutil.rmtree(d, ignore_errors=True)
        self.assertEqual({p: md5(p) for p in self.protected}, self.protected)   # real session untouched
        self.assertFalse((REAL / mo.KRR_FILENAME).exists())

    def copy_session(self) -> Path:
        d = app.new_session("_test")
        shutil.copy2(REAL / cb.CAL_FILENAME, d / cb.CAL_FILENAME)
        shutil.copy2(REAL / "calibration_data_session_meta.json", d / "calibration_data_session_meta.json")
        return d


class TestCli(Base):
    def test_default_is_polyridge2(self):
        seen = {}
        with mock.patch.object(app, "latest_model", return_value=REAL / cb.MODEL_FILENAME), \
                mock.patch.object(app, "run_final_evaluation", side_effect=lambda m: seen.setdefault("m", m) and None):
            app.main(["--use-last", "--evaluate"])
        self.assertEqual(seen["m"], REAL / cb.MODEL_FILENAME)

    def test_invalid_and_conflicting_options(self):
        with self.assertRaises(SystemExit):
            app.main(["--model-type", "svr", "--list"])
        with self.assertRaises(SystemExit):
            app.main(["--model", "phase5_results/gaze_model_v2.pkl", "--model-type", "krr"])

    def test_help_lists_option(self):
        with self.assertRaises(SystemExit), mock.patch("sys.stdout") as out:
            app.main(["--help"])
        text = "".join(c.args[0] for c in out.write.call_args_list)
        self.assertIn("--model-type {polyridge2,krr}", text)

    def test_krr_routes_to_separate_file_of_same_session(self):
        d = self.copy_session()
        default = cb.train(d)
        seen = {}
        with mock.patch.object(app, "latest_model", return_value=default), \
                mock.patch.object(app, "run_final_evaluation", side_effect=lambda m: seen.setdefault("eval", m) and None), \
                mock.patch.object(app, "run_tracking", side_effect=lambda m, *a: seen.setdefault("track", m) and 0):
            app.main(["--use-last", "--evaluate", "--model-type", "krr"])
            app.main(["--use-last", "--model-type", "krr"])
        self.assertEqual(seen["eval"], d / mo.KRR_FILENAME)
        self.assertEqual(seen["track"], d / mo.KRR_FILENAME)


class TestTraining(Base):
    def test_same_data_separate_files_default_unchanged(self):
        d = self.copy_session()
        default = cb.train(d)
        h = md5(default)
        krr = mo.train_krr(d)
        self.assertEqual(md5(default), h)                              # default model not touched
        self.assertNotEqual(krr, default)
        b0, b1 = joblib.load(default), joblib.load(krr)
        for k in ("feature_names", "trained_on", "trained_on_md5", "n_training_samples", "calibration_screen",
                  "feature_set_version", "blink_threshold", "output"):
            self.assertEqual(b0[k], b1[k], k)                          # same samples, features, screen
        self.assertEqual(b1["feature_names"], F)
        self.assertEqual(b1["model_type"], "krr")
        self.assertIn("EXPERIMENTAL", b1["model_description"])
        self.assertTrue((d / mo.KRR_CONFIG_FILENAME).exists())
        with self.assertRaises(FileExistsError):
            mo.train_krr(d)                                            # never overwrites

    def test_hyperparameters_and_predictions_match_experiment_a(self):
        import sys
        sys.path.insert(0, str(P / "accuracy_improvement" / "experiment_a_models"))
        import experiment_a as ea
        d = self.copy_session()
        krr = joblib.load(mo.train_krr(d))["pipeline"]
        km = krr.named_steps["model"]
        self.assertEqual((km.kernel, km.alpha, km.gamma), ("rbf", 0.01, 0.01))
        cal = pd.read_csv(d / cb.CAL_FILENAME)
        X, Y = cal[F].to_numpy(float), cal[["target_x_norm", "target_y_norm"]].to_numpy(float)
        ref = ea.make({"kind": "krr", "alpha": 0.01, "gamma": 0.01}).fit(X, Y)
        np.testing.assert_allclose(krr.predict(X), ref.predict(X), atol=1e-12)

    def test_checks_and_runtime_accept_krr(self):
        d = self.copy_session()
        cb.train(d)
        p = mo.model_for_session(d / cb.MODEL_FILENAME, "krr")        # trains it (missing)
        self.assertEqual(p, d / mo.KRR_FILENAME)
        info = cb.check_session_model(p)
        self.assertEqual(info["trained_on"], cb.rel(d / cb.CAL_FILENAME))
        h = md5(p)
        self.assertEqual(mo.model_for_session(d / cb.MODEL_FILENAME, "krr"), p)   # reused, not retrained
        self.assertEqual(md5(p), h)
        self.assertEqual(mo.model_for_session(d / cb.MODEL_FILENAME, "polyridge2"), d / cb.MODEL_FILENAME)
        with self.assertRaises(ValueError):
            mo.model_for_session(d / cb.MODEL_FILENAME, "svr")

        # runtime path used by tracking and evaluation: GazePredictor + GazeTracker + EMA 0.3
        cal = pd.read_csv(d / cb.CAL_FILENAME)
        for path in (d / cb.MODEL_FILENAME, p):
            pred = gr.GazePredictor(path)
            self.assertEqual(pred.feature_names, F)
            self.assertIsNotNone(pred.feature_ranges)
            tr = gr.GazeTracker(pred, 1920, 1080, gr.EMASmoother(alpha=0.3), hold_s=0.3)
            errs = []
            for i, row in cal.iloc[::10].iterrows():
                feats = {k: float(row[k]) for k in ef.ALL_FEATURE_NAMES if k in row}
                s = tr.step(ef.FeatureResult(True, "ok", feats, {}), i * 0.5)   # gaps > 0.5 s: no smoothing carry-over
                self.assertTrue(s.valid)
                errs.append(np.hypot(s.raw_x_px - row.target_x_px, s.raw_y_px - row.target_y_px))
            self.assertLess(np.mean(errs), 150)          # sanity: in-sample predictions are on the right targets

    def test_end_to_end_simulated_calibration(self):
        import test_calibration_posture as tcp
        model = app.calibrate_and_train(method="posture", rounds=4, runner=tcp.fake_runner_from("simulated_good"),
                                        ask=lambda q: "n")
        self.assertIsNotNone(model)
        h = md5(model)
        krr = mo.model_for_session(model, "krr")
        self.assertEqual(md5(model), h)
        self.assertEqual(sorted(p.name for p in model.parent.glob("gaze_model_session*.pkl")),
                         sorted([cb.MODEL_FILENAME, mo.KRR_FILENAME]))
        self.assertEqual(joblib.load(krr)["n_training_samples"], joblib.load(model)["n_training_samples"])


class TestAnalysisScripts(unittest.TestCase):
    def test_compare_rounds_ignores_krr_runs(self):
        src = (P / "accuracy_improvement/error_analysis_v2/compare_rounds.py").read_text(encoding="utf-8")
        self.assertIn('s.get("model") != cb.MODEL_FILENAME', src)


if __name__ == "__main__":
    unittest.main()
