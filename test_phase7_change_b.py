"""
test_phase7_change_b.py
=======================

Tests for the Change B workflow (no webcam needed).

    python -m unittest -v test_phase7_change_b

Training/evaluation tests use a COPY of calibration_data_v2.csv as stand-in
data in a temporary folder phase7_results/change_b/_test_*, which is deleted
afterwards. These are workflow tests, not accuracy results.
"""

import hashlib
import json
import shutil
import unittest
import uuid
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

import phase7_change_b as cb

P = cb.P
PROTECTED = {
    "calibration_data.csv": "8bc65105829f172163171a2aecd31e29",
    "calibration_data_v2.csv": "eca61772ca079dd7392d6b32e8037971",
    "calibration_data_v2_meta.json": "d75e95b4cc656e07151ed7982a85200c",
    "gaze_model.pkl": "f67d0a7130297433a06d19b2379f7103",
    "phase5_results/gaze_model_v2.pkl": "7da6b62665e4d67e8c28f87450109d55",
    "phase5_results/gaze_model_v2_config.json": "75a2d2ba070304649ed786826216c7d4",
    "phase6_results/evaluate_20261113_195848/tracking_log.csv": "19a49449b9633462353b6bef6691e157",
    "phase6_results/evaluate_20261113_195848/summary.json": "031c9edc54ac35a5fa28207c04269137",
    "phase7_results/change_a/evaluate_20261113_202618/tracking_log.csv": "43adde4a0d92765d333678f41f9df9a1",
    "phase7_results/change_a/evaluate_20261113_202618/summary.json": "cba1702e69453ea1d6f08fdc82d94ce0",
    "phase7_results/change_a/evaluate_20261113_202618/change_a_report.md": "e022ce04a8d4789ff0ad89a6c44f871d",
    "eye_features.py": "37a6a8b1e8758859fc8356366f609398",
    "calibration_v2.py": "a1e428f8a17ee9a0a0f4ec7da4ee249e",
    "gaze_runtime.py": "a33a58912e269eb44fbd6306238f4047",
    "realtime_gaze_tracking.py": "44ada6b6647bdccbd5bc367203162205",  # 2026-11-25 webcam preview + gaze panel (user request); previous c535aba7..., backup accuracy_improvement/before_webcam_preview/
    "train_gaze_model_v2.py": "e354cd86631ffee6394bd2cb840e7c60",
    "verify_calibration_v2.py": "c09b8583f37d4735fccf014c2fbcedd2",
    "phase7_instrumentation.py": "372cb50d5c0953b49416e062fc342b1b",
    "phase7_change_a_analysis.py": "7a8014247c3279e8ed75618e0c3643e4",
}


def make_test_session() -> Path:
    """Session folder with a COPY of the original calibration as stand-in data."""
    d = cb.CHANGE_B_DIR / f"_test_{uuid.uuid4().hex[:8]}"
    d.mkdir(parents=True)
    shutil.copy2(cb.ORIG_CAL_CSV, d / cb.CAL_FILENAME)
    shutil.copy2(cb.ORIG_CAL_META, d / (Path(cb.CAL_FILENAME).stem + "_meta.json"))
    return d


class TestCalibrationSettings(unittest.TestCase):
    def test_same_procedure_as_original(self):
        d = cb.CHANGE_B_DIR / "_test_settings"
        cfg = cb.calibration_settings(d)
        orig = json.loads(cb.ORIG_CAL_META.read_text())["settings"]
        for k in cb.FIXED_CAL_SETTINGS:
            self.assertEqual(getattr(cfg, k), orig[k], k)
        self.assertEqual(Path(cfg.output), (d / cb.CAL_FILENAME).resolve())
        self.assertIsNone(cfg.seed)                      # randomised order, as originally

    def test_output_outside_change_b_refused(self):
        for bad in (P, P / "phase5_results", P / "phase7_results" / "change_a" / "x"):
            with self.assertRaises(ValueError):
                cb.calibration_settings(bad)


class TestPostCalibration(unittest.TestCase):
    def test_quality_summary_and_verification_on_session_copy(self):
        d = make_test_session()
        try:
            q = cb.post_calibration(d)
            self.assertEqual(q["n_samples"], 270)
            self.assertEqual(set(q["samples_per_target"].values()), {30})
            orig = pd.read_csv(cb.ORIG_CAL_CSV)
            self.assertAlmostEqual(q["posture_mean"]["face_y"], orig.face_y.mean())
            self.assertEqual(q["verification_exit_code"], 0)
            self.assertTrue((d / "verification" / "report.md").exists())
            self.assertIn("USABLE", q["verification_verdict"])
            self.assertTrue((d / "calibration_quality.json").exists())
            self.assertEqual(cb.md5(d / cb.CAL_FILENAME), cb.md5(cb.ORIG_CAL_CSV))  # verification is read-only
        finally:
            shutil.rmtree(d, ignore_errors=True)


class TestTrainingAndModelChecks(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.session = make_test_session()
        cls.model_path = cb.train(cls.session)
        cls.bundle = joblib.load(cls.model_path)
        cls.ref = joblib.load(cb.PHASE5_MODEL)

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.session, ignore_errors=True)

    def test_exact_features_and_order(self):
        self.assertEqual(self.bundle["feature_names"], cb.EXPECTED_FEATURES)
        self.assertEqual(self.bundle["pipeline"].n_features_in_, 8)

    def test_identical_pipeline_and_hyperparameters(self):
        def params(p):
            return {k: repr(v) for k, v in p.get_params(deep=True).items() if not hasattr(v, "fit")}
        self.assertEqual(params(self.bundle["pipeline"]), params(self.ref["pipeline"]))
        self.assertEqual([n for n, _ in self.bundle["pipeline"].steps], ["scale", "poly", "scale_poly", "model"])

    def test_same_data_gives_same_model_as_phase5(self):
        # Trained on a copy of the Phase 5 data, the cloned pipeline must reproduce
        # the Phase 5 model exactly: proof that nothing in the configuration changed.
        X = pd.read_csv(cb.ORIG_CAL_CSV)[cb.EXPECTED_FEATURES].to_numpy(float)
        np.testing.assert_allclose(self.bundle["pipeline"].predict(X), self.ref["pipeline"].predict(X),
                                   rtol=0, atol=1e-12)

    def test_provenance_recorded(self):
        self.assertEqual(self.bundle["trained_on"], cb.rel(self.session / cb.CAL_FILENAME))
        self.assertEqual(self.bundle["trained_on_md5"], cb.md5(self.session / cb.CAL_FILENAME))
        self.assertIn("gaze_model_v2.pkl", self.bundle["configuration_source"])
        self.assertTrue((self.session / "gaze_model_session_config.json").exists())

    def test_refuses_to_overwrite_model(self):
        with self.assertRaises(FileExistsError):
            cb.train(self.session)

    def test_session_model_accepted_and_loaded_with_ranges(self):
        info = cb.check_session_model(self.model_path)
        self.assertEqual(info["model"], cb.rel(self.model_path))
        self.assertEqual(info["warnings"], [])

    def test_phase5_model_rejected_for_change_b(self):
        with self.assertRaises(RuntimeError):
            cb.check_session_model(cb.PHASE5_MODEL)

    def test_model_moved_away_from_its_calibration_rejected(self):
        other = cb.CHANGE_B_DIR / f"_test_{uuid.uuid4().hex[:8]}"
        other.mkdir()
        try:
            shutil.copy2(self.model_path, other / cb.MODEL_FILENAME)
            with self.assertRaises(RuntimeError):
                cb.check_session_model(other / cb.MODEL_FILENAME)
        finally:
            shutil.rmtree(other, ignore_errors=True)

    def test_eval_arguments_match_previous_evaluations(self):
        import realtime_gaze_tracking as rgt
        args = rgt.parse_args(cb.eval_argv(self.model_path))
        prev = json.loads((cb.CHANGE_A_EVAL / "summary.json").read_text())
        self.assertEqual(Path(args.model), self.model_path.resolve())
        self.assertEqual(args.mode, "evaluate")
        self.assertEqual(args.seed, prev["seed"])
        self.assertEqual((args.settle, args.collect, args.eval_rounds), (prev["settle_s"], prev["collect_s"], prev["rounds"]))
        self.assertEqual(args.alpha, prev["alpha"])
        self.assertEqual(args.hold, prev["hold_s"])

    def test_evaluate_checks_which_model_was_used(self):
        def fake_runner(model_name):
            def run(argv, out):
                d = out / "evaluate_20990101_000000"
                d.mkdir(parents=True)
                s = json.loads((cb.CHANGE_A_EVAL / "summary.json").read_text())
                s["model"] = model_name
                (d / "summary.json").write_text(json.dumps(s))
                shutil.copy2(cb.CHANGE_A_EVAL / "tracking_log.csv", d / "tracking_log.csv")
            return run
        run = cb.evaluate(self.session, runner=fake_runner(cb.MODEL_FILENAME))
        self.assertTrue((run / "change_b_eval_manifest.json").exists())
        self.assertTrue((run / "change_a_report.md").exists())
        shutil.rmtree(self.session / "evaluation")
        with self.assertRaises(RuntimeError):
            cb.evaluate(self.session, runner=fake_runner("gaze_model_v2.pkl"))
        shutil.rmtree(self.session / "evaluation")


class TestComparison(unittest.TestCase):
    """Runs the comparison on the REAL Phase 6 and Change A logs, with the Change A
    log standing in for Change B (so B == A by construction)."""

    @classmethod
    def setUpClass(cls):
        cls.session = make_test_session()
        cls.comp = cb.compare(cls.session, b_eval=cb.CHANGE_A_EVAL, out_dir=cls.session / "comparison")

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.session, ignore_errors=True)

    def test_known_values_reproduced(self):
        c = self.comp.set_index("evaluation")
        self.assertAlmostEqual(c.loc["1_phase6_old_model", "smooth_mean_px"], 156.39, places=2)
        a = json.loads((cb.CHANGE_A_EVAL / "change_a_metrics.json").read_text())
        self.assertAlmostEqual(c.loc["2_changeA_old_model", "smooth_mean_px"],
                               a["all_valid"]["smooth"]["all"]["euclid_mean_px"])
        self.assertEqual(c.loc["2_changeA_old_model", "valid_frames"], a["frame_accounting"]["valid_frames"])

    def test_phase6_has_no_head_or_steady_data(self):
        c = self.comp.set_index("evaluation").loc["1_phase6_old_model"]
        self.assertTrue(np.isnan(c.steady_frames) and np.isnan(c.eval_face_y))

    def test_identical_b_is_not_called_an_improvement(self):
        v = json.loads((self.session / "comparison" / "comparison_verdict.json").read_text())
        self.assertFalse(v["improvement_supported"])
        self.assertAlmostEqual(v["differences_vs_old_model"]["2_changeA_old_model"]["diff_mean_px"], 0.0)
        self.assertAlmostEqual(v["old_model_session_to_session_difference_px"], 202.49 - 156.39, places=1)

    def test_outputs_written(self):
        for f in ("before_after_comparison.csv", "per_target_comparison.csv", "comparison_report.md",
                  "comparison_verdict.json", "fig_b1_overall_error.png", "fig_b2_per_target.png", "fig_b3_posture.png"):
            self.assertTrue((self.session / "comparison" / f).exists(), f)

    def test_bootstrap_is_deterministic_and_brackets_mean(self):
        v = cb.eval_frames(cb.CHANGE_A_EVAL)
        v = v[v.valid.astype(bool)]
        b1, b2 = cb.visit_bootstrap(v), cb.visit_bootstrap(v)
        np.testing.assert_array_equal(b1, b2)
        lo, hi = np.percentile(b1, [2.5, 97.5])
        self.assertTrue(lo < 202.49 < hi)


class TestProtectedFiles(unittest.TestCase):
    def test_existing_files_unchanged(self):
        for relpath, h in PROTECTED.items():
            self.assertEqual(hashlib.md5((P / relpath).read_bytes()).hexdigest(), h, relpath)

    def test_no_test_folders_left_behind(self):
        # runs last alphabetically within this class; earlier classes clean up in tearDownClass
        leftovers = [d for d in cb.CHANGE_B_DIR.glob("_test_*") if d.is_dir()] if cb.CHANGE_B_DIR.exists() else []
        self.assertEqual(leftovers, [])


if __name__ == "__main__":
    unittest.main(verbosity=2)
