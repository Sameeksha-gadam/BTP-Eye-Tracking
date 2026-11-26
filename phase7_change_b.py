"""
phase7_change_b.py
==================

Phase 7 - Change B: same-session recalibration experiment.

ONE variable is changed: the model is fitted on a calibration recorded
immediately before the evaluation, instead of on calibration_data_v2.csv.
Everything else is the existing code with its existing settings:

  calibrate : calibration_v2.run_calibration() with default Settings, which are
              checked against calibration_data_v2_meta.json; only the output
              path differs. Then verify_calibration_v2.py (read-only) on the
              new data.
  train     : sklearn.clone() of the fitted Phase 5 pipeline (same steps and
              hyperparameters, weights discarded), fitted on the SAME 8 B_eye
              features in the SAME order. No model comparison or selection.
  evaluate  : the unchanged Phase 6 evaluation (via the Change A logging
              wrapper) with --model <new model> --seed 1794580128 and the
              default settle/collect/rounds of the previous evaluations.
  compare   : Phase 6 vs Change A vs Change B.

Everything new is written to phase7_results/change_b/session_<timestamp>/.

Commands:
    python phase7_change_b.py run              # calibrate -> train -> evaluate -> compare
    python phase7_change_b.py calibrate        # individual steps (for recovery)
    python phase7_change_b.py train    --session phase7_results/change_b/session_<ts>
    python phase7_change_b.py evaluate --session ...
    python phase7_change_b.py compare  --session ...
"""

from __future__ import annotations

import argparse
import dataclasses
import hashlib
import json
import subprocess
import sys
import warnings
from datetime import datetime
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

import eye_features as ef

P = ef.PROJECT_DIR
CHANGE_B_DIR = P / "phase7_results" / "change_b"
PHASE5_MODEL = P / "phase5_results" / "gaze_model_v2.pkl"
ORIG_CAL_CSV = P / "calibration_data_v2.csv"
ORIG_CAL_META = P / "calibration_data_v2_meta.json"
PHASE6_EVAL = P / "phase6_results" / "evaluate_20261113_195848"
CHANGE_A_EVAL = P / "phase7_results" / "change_a" / "evaluate_20261113_202618"

EVAL_SEED = 1794580128
EXPECTED_FEATURES = ["r_h_ratio", "r_v_axis", "r_v_lid", "r_openness",
                     "l_h_ratio", "l_v_axis", "l_v_lid", "l_openness"]
CAL_FILENAME = "calibration_data_session.csv"
MODEL_FILENAME = "gaze_model_session.pkl"
HEAD_COLUMNS = ["head_yaw", "head_pitch", "head_roll", "face_x", "face_y", "face_scale"]
# Settings that must equal the original calibration (output/seed/camera may differ).
FIXED_CAL_SETTINGS = ["rounds", "samples_per_visit", "settle_s", "interval_s", "visit_timeout_s",
                      "max_face_speed", "max_head_speed", "max_eye_speed"]


def md5(path: Path) -> str:
    return hashlib.md5(Path(path).read_bytes()).hexdigest()


def rel(path: Path) -> str:
    return Path(path).resolve().relative_to(P).as_posix()


# 1. Calibration

def calibration_settings(session_dir: Path):
    """Default calibration Settings with only `output` changed, after checking
    that every procedural setting equals the original calibration's."""
    from calibration_v2 import Settings
    session_dir = Path(session_dir).resolve()
    if CHANGE_B_DIR.resolve() not in session_dir.parents:
        raise ValueError(f"Session folder must be inside {CHANGE_B_DIR}")
    cfg = Settings(output=str(session_dir / CAL_FILENAME))
    orig = json.loads(ORIG_CAL_META.read_text(encoding="utf-8"))["settings"]
    diff = {k: (getattr(cfg, k), orig[k]) for k in FIXED_CAL_SETTINGS if getattr(cfg, k) != orig[k]}
    if diff:
        raise RuntimeError(f"Calibration settings differ from the original calibration: {diff}")
    return cfg


def new_session_dir() -> Path:
    d = CHANGE_B_DIR / f"session_{datetime.now():%Y%m%d_%H%M%S}"
    d.mkdir(parents=True, exist_ok=False)
    return d


def calibration_quality(session_dir: Path) -> dict:
    """Posture and sample-quality summary of the new calibration."""
    csv = session_dir / CAL_FILENAME
    meta = json.loads((session_dir / (Path(CAL_FILENAME).stem + "_meta.json")).read_text(encoding="utf-8"))
    df = pd.read_csv(csv)
    orig = pd.read_csv(ORIG_CAL_CSV)
    q = {
        "csv": rel(csv), "csv_md5": md5(csv), "n_samples": int(len(df)),
        "samples_per_target": {int(k): int(v) for k, v in df.target_id.value_counts().sort_index().items()},
        "samples_per_round": {int(k): int(v) for k, v in df.round_id.value_counts().sort_index().items()},
        "incomplete_visits": meta.get("incomplete_visits", []),
        "rejected_counts": meta.get("rejected_counts", {}),
        "missing_values": int(df[ef.ALL_FEATURE_NAMES].isna().sum().sum()),
        "duration_s": meta.get("duration_s"), "seed": meta.get("seed"),
        "screen": [meta.get("screen_w"), meta.get("screen_h")], "camera": [meta.get("frame_w"), meta.get("frame_h")],
        "posture_mean": {c: float(df[c].mean()) for c in HEAD_COLUMNS},
        "posture_std": {c: float(df[c].std()) for c in HEAD_COLUMNS},
        "original_calibration_posture_mean": {c: float(orig[c].mean()) for c in HEAD_COLUMNS},
        "mean_motion_at_sample": {c: float(df[c].mean()) for c in ("face_speed", "head_speed", "eye_speed")},
    }
    (session_dir / "calibration_quality.json").write_text(json.dumps(q, indent=2), encoding="utf-8")
    return q


def calibrate(session_dir: Path | None = None) -> Path | None:
    import calibration_v2
    session_dir = Path(session_dir) if session_dir else new_session_dir()
    cfg = calibration_settings(session_dir)           # validates the folder location first
    session_dir.mkdir(parents=True, exist_ok=True)
    print(f"Change B calibration -> {cfg.output}")
    print("Settings (identical to the original calibration): "
          + ", ".join(f"{k}={getattr(cfg, k)}" for k in FIXED_CAL_SETTINGS))
    code = calibration_v2.run_calibration(cfg)
    if code != 0 or not (session_dir / CAL_FILENAME).exists():
        print(f"Calibration did not complete (exit code {code}). Nothing will be trained. "
              f"Any partial data is in {session_dir}.")
        return None
    post_calibration(session_dir)
    return session_dir


def post_calibration(session_dir: Path) -> dict:
    """Quality summary + the Phase 4 verification script on the NEW data (read-only)."""
    session_dir = Path(session_dir)
    q = calibration_quality(session_dir)
    print(f"Calibration saved: {q['n_samples']} samples, per target {q['samples_per_target']}, "
          f"incomplete visits {len(q['incomplete_visits'])}")
    with open(session_dir / "verification_console.txt", "w", encoding="utf-8") as fh:
        r = subprocess.run([sys.executable, str(P / "verify_calibration_v2.py"),
                            "--csv", str(session_dir / CAL_FILENAME), "--out", str(session_dir / "verification")],
                           check=False, stdout=fh, stderr=subprocess.STDOUT)
    q["verification_exit_code"] = r.returncode
    report = session_dir / "verification" / "report.md"
    if report.exists():
        verdict = [l for l in report.read_text(encoding="utf-8").splitlines() if l.startswith("**Verdict")]
        q["verification_verdict"] = verdict[0] if verdict else None
        print(q["verification_verdict"])
    (session_dir / "calibration_quality.json").write_text(json.dumps(q, indent=2), encoding="utf-8")
    return q


# 2. Training (fixed configuration, no selection)

def load_reference_bundle() -> dict:
    b = joblib.load(PHASE5_MODEL)
    if list(b["feature_names"]) != EXPECTED_FEATURES or b["model_name"] != "PolyRidge2":
        raise RuntimeError("Phase 5 model is not the expected B_eye PolyRidge2 configuration")
    return b


def train(session_dir: Path, csv_name: str = CAL_FILENAME) -> Path:
    from sklearn.base import clone
    session_dir = Path(session_dir)
    csv = session_dir / csv_name
    ref = load_reference_bundle()
    df = pd.read_csv(csv)
    missing = [c for c in EXPECTED_FEATURES + ["target_x_norm", "target_y_norm"] if c not in df.columns]
    if missing:
        raise ValueError(f"{csv} lacks columns {missing}")
    if df[EXPECTED_FEATURES].isna().any().any() or not np.isfinite(df[EXPECTED_FEATURES].to_numpy()).all():
        raise ValueError("Calibration data contains missing or non-finite feature values")
    if df.target_id.nunique() != 9:
        raise ValueError(f"Expected 9 calibration targets, found {df.target_id.nunique()}")

    pipe = clone(ref["pipeline"])                     # same steps + hyperparameters, unfitted
    X = df[EXPECTED_FEATURES].to_numpy(float)
    Y = df[["target_x_norm", "target_y_norm"]].to_numpy(float)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        pipe.fit(X, Y)

    meta = json.loads((csv.with_name(csv.stem + "_meta.json")).read_text(encoding="utf-8"))
    W, H = int(meta["screen_w"]), int(meta["screen_h"])
    # Descriptive only (NOT used for any decision): same fixed configuration,
    # in-sample and leave-one-round-out error on the new calibration.
    pred = pipe.predict(X) * [W - 1, H - 1]
    in_sample = float(np.hypot(*(pred - df[["target_x_px", "target_y_px"]].to_numpy()).T).mean())
    loro = []
    for r in sorted(df.round_id.unique()):
        tr, te = df.round_id != r, df.round_id == r
        m = clone(ref["pipeline"])
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            m.fit(X[tr], Y[tr])
        p = m.predict(X[te]) * [W - 1, H - 1]
        loro.append(float(np.hypot(*(p - df.loc[te, ["target_x_px", "target_y_px"]].to_numpy()).T).mean()))

    import sklearn
    bundle = {
        "pipeline": pipe,
        "feature_names": list(EXPECTED_FEATURES),
        "feature_group": ref["feature_group"], "model_name": ref["model_name"],
        "model_description": ref["model_description"],
        "output": ref["output"],
        "feature_set_version": ref["feature_set_version"],
        "blink_threshold": ref["blink_threshold"],
        "trained_on": rel(csv), "trained_on_md5": md5(csv),
        "n_training_samples": int(len(df)),
        "calibration_screen": [W, H],
        "configuration_source": f"sklearn.clone of {rel(PHASE5_MODEL)} (md5 {md5(PHASE5_MODEL)})",
        "selection_rule": "none - fixed Phase 5 configuration (Change B)",
        "descriptive_errors_px": {"in_sample (optimistic)": in_sample,
                                  "LORO_within_new_calibration": float(np.mean(loro)),
                                  "LORO_folds": loro},
        "sklearn_version": sklearn.__version__,
        "created": datetime.now().isoformat(timespec="seconds"),
    }
    model_path = session_dir / MODEL_FILENAME
    if model_path.exists():
        raise FileExistsError(f"{model_path} already exists; refusing to overwrite")
    joblib.dump(bundle, model_path)
    cfg = {k: v for k, v in bundle.items() if k != "pipeline"}
    cfg["pipeline_repr"] = repr(pipe)
    cfg["pipeline_params"] = {k: repr(v) for k, v in pipe.get_params(deep=True).items()
                              if not hasattr(v, "fit")}
    cfg["model_md5"] = md5(model_path)
    (session_dir / "gaze_model_session_config.json").write_text(json.dumps(cfg, indent=2), encoding="utf-8")
    print(f"Model saved: {model_path.name} (in-sample {in_sample:.1f} px, within-calibration LORO "
          f"{np.mean(loro):.1f} px; descriptive only)")
    return model_path


# 3. Evaluation (unchanged procedure, new model)

def check_session_model(model_path: Path) -> dict:
    """Refuse to evaluate unless the model is the session model with the exact features."""
    import gaze_runtime as gr
    model_path = Path(model_path).resolve()
    if model_path == PHASE5_MODEL.resolve() or md5(model_path) == md5(PHASE5_MODEL):
        raise RuntimeError("This is the Phase 5 model, not the Change B session model")
    pred = gr.GazePredictor(model_path)
    if pred.feature_names != EXPECTED_FEATURES:
        raise RuntimeError(f"Unexpected features {pred.feature_names}")
    expected_csv = (model_path.parent / CAL_FILENAME).resolve()
    if (P / pred.bundle["trained_on"]).resolve() != expected_csv:
        raise RuntimeError(f"Model was trained on {pred.bundle['trained_on']}, not this session's calibration")
    if pred.feature_ranges is None:
        raise RuntimeError("Training-range check unavailable (training CSV missing or changed)")
    return {"model": rel(model_path), "model_md5": md5(model_path), "trained_on": pred.bundle["trained_on"],
            "warnings": pred.warnings}


def eval_argv(model_path: Path) -> list[str]:
    """Same as the previous evaluations: seed 1794580128 and the default
    settle (1.2 s), collect (2.0 s), rounds (2), alpha (0.3)."""
    return ["--mode", "evaluate", "--seed", str(EVAL_SEED), "--model", str(Path(model_path).resolve())]


def evaluate(session_dir: Path, runner=None) -> Path | None:
    import phase7_change_a_analysis as an
    import phase7_instrumentation as p7
    session_dir = Path(session_dir)
    model_path = session_dir / MODEL_FILENAME
    info = check_session_model(model_path)
    out = session_dir / "evaluation"
    argv = eval_argv(model_path)
    print("Evaluation with:", " ".join(argv))
    if runner is None:
        with p7.instrumented(results_dir=out) as rgt:
            rgt.main(argv)
    else:
        runner(argv, out)
    runs = sorted(out.glob("evaluate_*"))
    if not runs:
        print("No evaluation folder was produced.")
        return None
    run = runs[-1]
    summary = json.loads((run / "summary.json").read_text(encoding="utf-8"))
    if summary.get("model") != MODEL_FILENAME:
        raise RuntimeError(f"Evaluation used model {summary.get('model')!r}, expected {MODEL_FILENAME}")
    if summary.get("seed") != EVAL_SEED:
        raise RuntimeError(f"Evaluation seed {summary.get('seed')} != {EVAL_SEED}")
    (run / "change_b_eval_manifest.json").write_text(json.dumps({**info, "argv": argv}, indent=2), encoding="utf-8")
    if (run / "tracking_log.csv").exists():
        an.analyse(run / "tracking_log.csv", run)
    return run


# 4. Comparison

COMPARE_RULE = (
    "Pre-specified decision rule (written before the Change B data existed): Change B is called an "
    "improvement only if (1) its mean smoothed error is lower than BOTH old-model evaluations, (2) the "
    "95 % bootstrap interval (resampling visits) of the difference to each excludes 0, and (3) the "
    "improvement over each is larger than the difference between the two old-model sessions, which "
    "measures ordinary session-to-session variability with an unchanged model.")


def eval_frames(eval_dir: Path) -> pd.DataFrame:
    df = pd.read_csv(Path(eval_dir) / "tracking_log.csv")
    c = df[df.phase == "collect"].copy()
    return c


def visit_bootstrap(valid: pd.DataFrame, n_boot: int = 2000, seed: int = 0) -> np.ndarray:
    """Bootstrap distribution of the mean smoothed error, resampling VISITS
    (frames within a visit are not independent)."""
    e = np.hypot(valid.smooth_x_px - valid.target_x_px, valid.smooth_y_px - valid.target_y_px)
    g = pd.DataFrame({"v": valid.visit_id.to_numpy(), "e": e.to_numpy()}).groupby("v").e.agg(["sum", "size"])
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(g), size=(n_boot, len(g)))
    return g["sum"].to_numpy()[idx].sum(1) / g["size"].to_numpy()[idx].sum(1)


def summarise_eval(name: str, eval_dir: Path, cal_csv: Path, W: int = 1920, H: int = 1080) -> dict:
    import phase7_change_a_analysis as an
    c = eval_frames(eval_dir)
    valid = c[c.valid.astype(bool)]
    m = an.subset_metrics(valid, W, H)
    has_p7 = "motion_verdict" in c.columns
    steady = valid[valid.motion_verdict == "ok"] if has_p7 else None
    row = {"evaluation": name, "folder": rel(eval_dir), "calibration": rel(cal_csv),
           "collect_frames": len(c), "valid_frames": len(valid),
           "steady_frames": len(steady) if has_p7 else np.nan}
    for kind in ("smooth", "raw"):
        a = m[kind]["all"]
        row.update({f"{kind}_mean_px": a["euclid_mean_px"], f"{kind}_median_px": a["euclid_median_px"],
                    f"{kind}_rmse_px": a["euclid_rmse_px"], f"{kind}_mae_x_px": a["mae_x_px"],
                    f"{kind}_mae_y_px": a["mae_y_px"], f"{kind}_visit_bias_px": m[kind]["visit_mean_error_px"],
                    f"{kind}_jitter_px": m[kind]["jitter_rms_px_median_over_visits"]})
    row["smooth_calibrated_mean_px"] = m["smooth"]["calibrated"]["euclid_mean_px"]
    row["smooth_novel_mean_px"] = m["smooth"]["novel"]["euclid_mean_px"]
    if has_p7 and len(steady):
        ms = an.subset_metrics(steady, W, H)["smooth"]["all"]
        row.update(steady_smooth_mean_px=ms["euclid_mean_px"], steady_smooth_median_px=ms["euclid_median_px"])
    row["clamped_fraction"] = float(valid.clamped.astype(bool).mean())
    row["out_of_range_fraction"] = float(valid.out_of_range.fillna("").astype(str).ne("").mean())
    cal = pd.read_csv(cal_csv)
    for col in HEAD_COLUMNS:
        row[f"cal_{col}"] = float(cal[col].mean())
        row[f"eval_{col}"] = float(valid[col].mean()) if col in valid else np.nan
        row[f"dev_{col}"] = row[f"eval_{col}"] - row[f"cal_{col}"]
    boot = visit_bootstrap(valid)
    row["smooth_mean_ci95_low"], row["smooth_mean_ci95_high"] = np.percentile(boot, [2.5, 97.5])
    return row, valid, boot


def per_target_errors(valid: pd.DataFrame) -> pd.Series:
    return valid.assign(e=np.hypot(valid.smooth_x_px - valid.target_x_px, valid.smooth_y_px - valid.target_y_px)) \
        .groupby("target_id").e.mean()


def compare(session_dir: Path | None, b_eval: Path | None = None, out_dir: Path | None = None,
            a_eval: Path = CHANGE_A_EVAL, p6_eval: Path = PHASE6_EVAL) -> pd.DataFrame:
    session_dir = Path(session_dir) if session_dir else None
    if b_eval is None:
        runs = sorted((session_dir / "evaluation").glob("evaluate_*"))
        if not runs:
            raise FileNotFoundError("No Change B evaluation found in this session")
        b_eval = runs[-1]
    b_cal = (session_dir / CAL_FILENAME) if session_dir else ORIG_CAL_CSV
    out_dir = Path(out_dir or (session_dir / "comparison"))
    out_dir.mkdir(parents=True, exist_ok=True)

    rows, valids, boots = [], {}, {}
    for name, ev, cal in (("1_phase6_old_model", p6_eval, ORIG_CAL_CSV),
                          ("2_changeA_old_model", a_eval, ORIG_CAL_CSV),
                          ("3_changeB_session_model", b_eval, b_cal)):
        r, v, bt = summarise_eval(name, ev, cal)
        rows.append(r)
        valids[name], boots[name] = v, bt
    comp = pd.DataFrame(rows)
    comp.to_csv(out_dir / "before_after_comparison.csv", index=False)

    names = list(valids)
    pt = pd.DataFrame({n: per_target_errors(valids[n]) for n in names})
    ttype = valids[names[-1]].groupby("target_id").target_type.first()
    pt.insert(0, "type", ttype)
    pt.to_csv(out_dir / "per_target_comparison.csv")

    b = boots[names[2]]
    diffs = {}
    for ref in names[:2]:
        d = b - boots[ref]                      # independent sessions -> independent bootstraps
        diffs[ref] = {"diff_mean_px": float(comp.set_index("evaluation").loc[names[2], "smooth_mean_px"]
                                            - comp.set_index("evaluation").loc[ref, "smooth_mean_px"]),
                      "ci95": [float(x) for x in np.percentile(d, [2.5, 97.5])]}
    session_var = abs(comp.smooth_mean_px.iloc[1] - comp.smooth_mean_px.iloc[0])
    c1 = all(v["diff_mean_px"] < 0 for v in diffs.values())
    c2 = all(v["ci95"][1] < 0 for v in diffs.values())
    c3 = all(-v["diff_mean_px"] > session_var for v in diffs.values())
    verdict = {"rule": COMPARE_RULE, "differences_vs_old_model": diffs,
               "old_model_session_to_session_difference_px": float(session_var),
               "criterion_1_lower_than_both": c1, "criterion_2_ci_excludes_zero": c2,
               "criterion_3_exceeds_session_variability": c3, "improvement_supported": bool(c1 and c2 and c3)}
    (out_dir / "comparison_verdict.json").write_text(json.dumps(verdict, indent=2), encoding="utf-8")
    _figures(out_dir, comp, pt, names)
    _report(out_dir, comp, pt, verdict, names)
    return comp


def _figures(out_dir, comp, pt, names):
    import verify_calibration_v2 as viz
    plt = viz._setup_matplotlib()
    cols = [viz.ROUND_COLORS[1], viz.ROUND_COLORS[2], viz.ROUND_COLORS[3]]
    labels = ["Phase 6 (old model)", "Change A (old model)", "Change B (session model)"]

    fig, ax = plt.subplots(figsize=(8, 4.4), constrained_layout=True)
    m = comp.smooth_mean_px.to_numpy()
    err = np.vstack([m - comp.smooth_mean_ci95_low, comp.smooth_mean_ci95_high - m])
    ax.bar(range(3), m, color=cols, width=0.6, yerr=err, capsize=4, ecolor=viz.INK_2)
    for i, v in enumerate(m):
        ax.text(i + 0.32, v, f"{v:.0f}", va="center", fontsize=9)
    ax.set_xticks(range(3), labels)
    ax.set_ylabel("mean smoothed error (px)")
    ax.set_title("Live evaluation error (bars: 95 % bootstrap interval over visits)")
    ax.grid(axis="x", visible=False)
    fig.savefig(out_dir / "fig_b1_overall_error.png", dpi=130)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(12, 4.4), constrained_layout=True)
    x = np.arange(len(pt))
    for i, (n, c, l) in enumerate(zip(names, cols, labels)):
        ax.bar(x + (i - 1) * 0.27, pt[n], 0.26, color=c, label=l)
    ax.set_xticks(x, [f"T{t}\n{k}" for t, k in zip(pt.index, pt.type)])
    ax.set_ylabel("mean smoothed error (px)")
    ax.set_title("Per-target error in the three evaluations")
    ax.legend()
    ax.grid(axis="x", visible=False)
    fig.savefig(out_dir / "fig_b2_per_target.png", dpi=130)
    plt.close(fig)

    fig, axes = plt.subplots(1, 3, figsize=(13, 4), constrained_layout=True)
    for ax, col in zip(axes, ("face_y", "face_scale", "head_pitch")):
        for i, (n, c, l) in enumerate(zip(names, cols, labels)):
            r = comp.iloc[i]
            ax.scatter([i - 0.1], [r[f"cal_{col}"]], marker="s", s=60, facecolors="none", edgecolors=c)
            if np.isfinite(r[f"eval_{col}"]):
                ax.scatter([i + 0.1], [r[f"eval_{col}"]], marker="o", s=60, color=c)
                ax.plot([i - 0.1, i + 0.1], [r[f"cal_{col}"], r[f"eval_{col}"]], color=c)
        ax.set_xticks(range(3), ["Phase 6", "Change A", "Change B"])
        ax.set_title(f"{col}: square = calibration, dot = evaluation", fontsize=9)
    fig.suptitle("Posture during calibration vs evaluation (Phase 6 log has no head data)", color=viz.INK)
    fig.savefig(out_dir / "fig_b3_posture.png", dpi=130)
    plt.close(fig)


def _report(out_dir, comp, pt, verdict, names):
    c = comp.set_index("evaluation")
    L = ["# Change B - same-session recalibration: comparison", "",
         "| metric | Phase 6 (old model) | Change A (old model) | Change B (session model) |", "|---|---|---|---|"]
    fmt = lambda v: "n/a" if v is None or (isinstance(v, float) and not np.isfinite(v)) else (
        f"{v:.1f}" if isinstance(v, (float, np.floating)) else str(v))
    for k, lab in (("smooth_mean_px", "mean error (smoothed) px"), ("smooth_median_px", "median px"),
                   ("smooth_rmse_px", "RMSE px"), ("smooth_mae_x_px", "X MAE px"), ("smooth_mae_y_px", "Y MAE px"),
                   ("smooth_visit_bias_px", "per-visit average-gaze error px"), ("raw_jitter_px", "jitter raw px"),
                   ("smooth_jitter_px", "jitter smoothed px"), ("raw_mean_px", "mean error (raw) px"),
                   ("smooth_calibrated_mean_px", "calibrated targets px"), ("smooth_novel_mean_px", "novel targets px"),
                   ("steady_smooth_mean_px", "steady frames, mean px"), ("valid_frames", "valid frames"),
                   ("steady_frames", "steady frames"), ("clamped_fraction", "clamped fraction"),
                   ("out_of_range_fraction", "out-of-range fraction (vs own calibration)")):
        L.append(f"| {lab} | " + " | ".join(fmt(c.loc[n].get(k)) if "fraction" not in k else
                                             f"{c.loc[n][k]:.1%}" for n in names) + " |")
    L.append("| 95 % CI of mean (visit bootstrap) | " + " | ".join(
        f"{c.loc[n].smooth_mean_ci95_low:.0f}-{c.loc[n].smooth_mean_ci95_high:.0f}" for n in names) + " |")
    L += ["", "## Posture (mean during calibration -> mean during evaluation)", "",
          "| variable | " + " | ".join(names) + " |", "|---|---|---|---|"]
    for col in HEAD_COLUMNS:
        L.append(f"| {col} | " + " | ".join(
            f"{c.loc[n][f'cal_{col}']:.3f} -> {fmt(c.loc[n][f'eval_{col}'])}" for n in names) + " |")
    L += ["", "## Per-target mean smoothed error (px)", "```", pt.round(1).to_string(), "```", "",
          "## Decision", verdict["rule"], "",
          f"- Old-model session-to-session difference: {verdict['old_model_session_to_session_difference_px']:.1f} px"]
    for ref, d in verdict["differences_vs_old_model"].items():
        L.append(f"- Change B minus {ref}: {d['diff_mean_px']:+.1f} px (95 % CI {d['ci95'][0]:+.1f} to {d['ci95'][1]:+.1f})")
    L.append(f"- Criteria: lower than both = {verdict['criterion_1_lower_than_both']}, CI excludes 0 = "
             f"{verdict['criterion_2_ci_excludes_zero']}, exceeds session variability = "
             f"{verdict['criterion_3_exceeds_session_variability']}")
    L.append(f"- **Improvement supported by this rule: {verdict['improvement_supported']}**")
    L.append("\nOne session per condition: even a supported result shows what happened in these sessions, not a "
             "guaranteed effect in general.")
    (out_dir / "comparison_report.md").write_text("\n".join(L), encoding="utf-8")
    print("\n".join(L))


# CLI

def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("step", choices=["run", "calibrate", "train", "evaluate", "compare"])
    ap.add_argument("--session", default=None, help="existing session folder (train/evaluate/compare)")
    a = ap.parse_args(argv)
    if a.step in ("train", "evaluate", "compare") and not a.session:
        ap.error(f"'{a.step}' needs --session")
    session = Path(a.session).resolve() if a.session else None
    if a.step in ("run", "calibrate"):
        session = calibrate(session)
        if session is None:
            return 1
        print(f"\nSession folder: {session}")
        if a.step == "calibrate":
            return 0
    if a.step in ("run", "train"):
        train(session)
    if a.step in ("run", "evaluate"):
        if a.step == "run":
            print("\nNext: the EVALUATION starts. Stay seated exactly as you are; press SPACE when ready.")
        if evaluate(session) is None:
            return 1
    if a.step in ("run", "compare", "evaluate"):
        compare(session)
    return 0


if __name__ == "__main__":
    sys.exit(main())
