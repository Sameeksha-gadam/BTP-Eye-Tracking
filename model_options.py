"""
model_options.py - EXPERIMENTAL second model type for a real side-by-side comparison
(added 2026-11-23, Experiment A follow-up; see accuracy_improvement/experiment_a_models/).

    polyridge2 (DEFAULT, unchanged) : gaze_model_session.pkl, trained by phase7_change_b.train
    krr        (EXPERIMENTAL)       : gaze_model_session_krr.pkl
                                      StandardScaler -> KernelRidge(kernel="rbf", alpha=0.01, gamma=0.01)
                                      (candidate "S2" of Experiment A, chosen offline on calibration
                                      data only; NOT shown to be better in a real evaluation yet)

The experimental model is trained on EXACTLY the same calibration CSV, the same 8 features in
the same order, the same targets and screen size as the default model, and is stored in a
separate file next to it. The default model file is never written or modified here. The
runtime (gaze_runtime.GazePredictor, smoothing, overlay, evaluation) is unchanged: it accepts
any fitted pipeline with predict() on the 8 features.

Revert: delete this file and the --model-type option in eye_tracker_app.py (backup in
accuracy_improvement/experiment_a_models/before_model_type_option/). Existing
gaze_model_session_krr.pkl files can stay; nothing loads them without --model-type krr.
"""
from __future__ import annotations

import json
import warnings
from datetime import datetime
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

import phase7_change_b as cb

MODEL_TYPES = ("polyridge2", "krr")
DEFAULT_MODEL_TYPE = "polyridge2"
KRR_FILENAME = "gaze_model_session_krr.pkl"
KRR_CONFIG_FILENAME = "gaze_model_session_krr_config.json"
KRR_ALPHA = 0.01
KRR_GAMMA = 0.01


def make_krr_pipeline():
    from sklearn.kernel_ridge import KernelRidge
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import StandardScaler
    return Pipeline([("scale", StandardScaler()),
                     ("model", KernelRidge(kernel="rbf", alpha=KRR_ALPHA, gamma=KRR_GAMMA))])


def model_filename(model_type: str) -> str:
    if model_type not in MODEL_TYPES:
        raise ValueError(f"model_type must be one of {MODEL_TYPES}")
    return cb.MODEL_FILENAME if model_type == "polyridge2" else KRR_FILENAME


def train_krr(session_dir: Path, csv_name: str = cb.CAL_FILENAME) -> Path:
    """Train the experimental KRR model on the session's calibration (same data and checks
    as phase7_change_b.train). Refuses to overwrite an existing file."""
    session_dir = Path(session_dir)
    csv = session_dir / csv_name
    ref = cb.load_reference_bundle()
    df = pd.read_csv(csv)
    F = list(cb.EXPECTED_FEATURES)
    missing = [c for c in F + ["target_x_norm", "target_y_norm"] if c not in df.columns]
    if missing:
        raise ValueError(f"{csv} lacks columns {missing}")
    if df[F].isna().any().any() or not np.isfinite(df[F].to_numpy()).all():
        raise ValueError("Calibration data contains missing or non-finite feature values")
    if df.target_id.nunique() != 9:
        raise ValueError(f"Expected 9 calibration targets, found {df.target_id.nunique()}")
    model_path = session_dir / KRR_FILENAME
    if model_path.exists():
        raise FileExistsError(f"{model_path} already exists; refusing to overwrite")

    X = df[F].to_numpy(float)
    Y = df[["target_x_norm", "target_y_norm"]].to_numpy(float)
    pipe = make_krr_pipeline()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        pipe.fit(X, Y)
    meta = json.loads((csv.with_name(csv.stem + "_meta.json")).read_text(encoding="utf-8"))
    W, H = int(meta["screen_w"]), int(meta["screen_h"])
    T = df[["target_x_px", "target_y_px"]].to_numpy(float)
    in_sample = float(np.hypot(*(pipe.predict(X) * [W - 1, H - 1] - T).T).mean())
    loro = []
    for r in sorted(df.round_id.unique()):
        tr, te = (df.round_id != r).to_numpy(), (df.round_id == r).to_numpy()
        m = make_krr_pipeline().fit(X[tr], Y[tr])
        loro.append(float(np.hypot(*(m.predict(X[te]) * [W - 1, H - 1] - T[te]).T).mean()))

    import sklearn
    bundle = {
        "pipeline": pipe,
        "feature_names": F,
        "feature_group": ref["feature_group"],
        "model_name": "KRR_RBF (experimental)",
        "model_description": (f"StandardScaler -> KernelRidge(kernel='rbf', alpha={KRR_ALPHA}, gamma={KRR_GAMMA}). "
                              "EXPERIMENTAL candidate S2 of Experiment A (offline only, not validated live)."),
        "output": ref["output"],
        "feature_set_version": ref["feature_set_version"],
        "blink_threshold": ref["blink_threshold"],
        "trained_on": cb.rel(csv), "trained_on_md5": cb.md5(csv),
        "n_training_samples": int(len(df)),
        "calibration_screen": [W, H],
        "configuration_source": "accuracy_improvement/experiment_a_models (candidate S2, fixed hyperparameters)",
        "selection_rule": "fixed in advance from Experiment A (pooled LORO on other sessions' calibrations)",
        "model_type": "krr",
        "descriptive_errors_px": {"in_sample (optimistic)": in_sample,
                                  "LORO_within_new_calibration": float(np.mean(loro)),
                                  "LORO_folds": loro},
        "sklearn_version": sklearn.__version__,
        "created": datetime.now().isoformat(timespec="seconds"),
    }
    joblib.dump(bundle, model_path)
    cfg = {k: v for k, v in bundle.items() if k != "pipeline"}
    cfg["pipeline_repr"] = repr(pipe)
    cfg["model_md5"] = cb.md5(model_path)
    (session_dir / KRR_CONFIG_FILENAME).write_text(json.dumps(cfg, indent=2), encoding="utf-8")
    print(f"Experimental model saved: {model_path.name} (in-sample {in_sample:.1f} px, within-calibration "
          f"LORO {np.mean(loro):.1f} px; descriptive only)")
    return model_path


def model_for_session(default_model: Path, model_type: str) -> Path:
    """Path of the requested model type in the same session folder as `default_model`.
    'polyridge2' returns `default_model` unchanged. 'krr' returns the experimental model,
    training it from the same calibration if it does not exist yet (new file only)."""
    default_model = Path(default_model)
    if model_type == "polyridge2":
        return default_model
    if model_type != "krr":
        raise ValueError(f"model_type must be one of {MODEL_TYPES}")
    p = default_model.parent / KRR_FILENAME
    if not p.exists():
        print(f"\nTRAINING the EXPERIMENTAL model ({KRR_FILENAME}) on the same calibration")
        train_krr(default_model.parent)
    cb.check_session_model(p)          # same checks as the default model (features, calibration file, ranges)
    return p
