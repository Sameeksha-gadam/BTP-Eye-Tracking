"""
eye_tracker_app.py
==================

FINAL APPLICATION: one command for the complete eye-tracking workflow.

    python eye_tracker_app.py
        1. Calibration (face/eye check on the intro screen, then 3 rounds x 9 targets)
        2. Quality check of the new calibration (Phase 4 verification)
        3. Training of the calibration-specific model (fixed B_eye + PolyRidge2 configuration)
        4. Real-time gaze tracking with the transparent overlay

    python eye_tracker_app.py --use-last
        Skip calibration and track with the most recent calibration-specific model.
    python eye_tracker_app.py --model PATH
        Track with a specific model file (e.g. phase5_results/gaze_model_v2.pkl).
    python eye_tracker_app.py --evaluate [--use-last]
        Final evaluation: (calibrate + train, unless --use-last) then the standard
        13-target ground-truth evaluation (seed 1794580128), plus a comparison with
        the earlier Phase 6 / Phase 7 evaluations.
    python eye_tracker_app.py --calibration v2
        Use the ORIGINAL calibration_v2 workflow instead of the P1 posture-consistent
        calibration (default since 2026-11-17; see posture_calibration_report.md).
    python eye_tracker_app.py --evaluate --calibration-rounds 4
        Optional experiment: 4 calibration rounds instead of 3 (same targets and
        settings; see accuracy_improvement/error_analysis_v2/error_analysis_report.md).
    python eye_tracker_app.py --evaluate [--use-last] --model-type krr
        EXPERIMENTAL: track / evaluate with the kernel-ridge model (model_options.py) trained
        on the SAME calibration. The default PolyRidge2 model is still trained and saved
        unchanged (gaze_model_session.pkl); the experimental one is saved separately
        (gaze_model_session_krr.pkl). Default: --model-type polyridge2.
    python eye_tracker_app.py --list
        Show the calibration sessions that exist.
    python eye_tracker_app.py --results
        Table of all real evaluations so far (final_results/measured_results_to_date.md).

Tracking controls (control panel window):
    [Pause] / [Resume] button or P key : hide the marker and stop logging (camera stays on)
    [Exit] button, Q or Esc            : stop tracking and close everything
    S smoothing on/off, R raw marker, + / - smoothing strength
The mouse cursor is never moved or clicked.

Everything this program writes goes to final_results/sessions/session_<timestamp>/.
It REUSES the existing components unchanged:
    calibration_v2.run_calibration        (calibration procedure and settings)
    phase7_change_b.post_calibration      (quality summary + verify_calibration_v2.py)
    phase7_change_b.train                 (sklearn.clone of the Phase 5 pipeline)
    phase7_change_b.check_session_model   (model/feature/provenance checks)
    gaze_runtime + realtime_gaze_tracking (prediction, smoothing, overlay, evaluation)
    phase7_instrumentation                (head-pose / steady-fixation logging in evaluation)
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime
from pathlib import Path

import eye_features as ef
import gaze_runtime as gr

P = ef.PROJECT_DIR
FINAL_DIR = P / "final_results"
SESSIONS_DIR = FINAL_DIR / "sessions"
EVAL_SEED = 1794580128


# Calibration and training (reused components)

def calibration_settings(session_dir: Path):
    """Default calibration_v2 Settings; only the output path differs. Procedural
    settings are checked against the original calibration (same rule as Change B)."""
    import phase7_change_b as cb
    from calibration_v2 import Settings
    session_dir = Path(session_dir).resolve()
    if SESSIONS_DIR.resolve() not in session_dir.parents:
        raise ValueError(f"Session folder must be inside {SESSIONS_DIR}")
    cfg = Settings(output=str(session_dir / cb.CAL_FILENAME))
    orig = json.loads(cb.ORIG_CAL_META.read_text(encoding="utf-8"))["settings"]
    diff = {k: (getattr(cfg, k), orig[k]) for k in cb.FIXED_CAL_SETTINGS if getattr(cfg, k) != orig[k]}
    if diff:
        raise RuntimeError(f"Calibration settings differ from the validated procedure: {diff}")
    return cfg


def new_session(suffix: str = "") -> Path:
    d = SESSIONS_DIR / f"session_{datetime.now():%Y%m%d_%H%M%S}{suffix}"
    d.mkdir(parents=True, exist_ok=False)
    return d


CALIBRATION_ROUNDS = (3, 4)   # 3 = validated default; 4 = optional experiment (2026-11-22)


def posture_calibration_settings(session_dir: Path, rounds: int = 3):
    """P1 posture-consistent calibration settings. The calibration procedure itself
    (rounds, samples, settle, interval, timeout, motion limits) must still equal the
    validated calibration_v2 procedure; only the posture gate is added.
    rounds=4 (optional experiment): one extra round of the SAME 9 targets; every other
    procedural setting is still checked (accuracy_improvement/error_analysis_v2)."""
    import calibration_posture as cp
    import phase7_change_b as cb
    if rounds not in CALIBRATION_ROUNDS:
        raise ValueError(f"rounds must be one of {CALIBRATION_ROUNDS}")
    session_dir = Path(session_dir).resolve()
    if SESSIONS_DIR.resolve() not in session_dir.parents:
        raise ValueError(f"Session folder must be inside {SESSIONS_DIR}")
    cfg = cp.PostureSettings(output=str(session_dir / cb.CAL_FILENAME))
    orig = json.loads(cb.ORIG_CAL_META.read_text(encoding="utf-8"))["settings"]
    diff = {k: (getattr(cfg, k), orig[k]) for k in cb.FIXED_CAL_SETTINGS if getattr(cfg, k) != orig[k]}
    if diff:
        raise RuntimeError(f"Calibration settings differ from the validated procedure: {diff}")
    cfg.rounds = rounds
    return cfg


def quality_problems(q: dict) -> list[str]:
    """Reasons NOT to train on a calibration (hard failures only)."""
    probs = []
    if q.get("n_samples", 0) < 9 * 10:
        probs.append(f"only {q.get('n_samples')} samples")
    if len(q.get("samples_per_target", {})) != 9:
        probs.append("not all 9 targets have samples")
    if q.get("missing_values", 0):
        probs.append(f"{q['missing_values']} missing feature values")
    v = q.get("verification_verdict") or ""
    if "NOT SUITABLE" in v:
        probs.append("verification verdict: NOT SUITABLE")
    return probs


def posture_calibrate_once(camera: int = 0, runner=None, rounds: int = 3) -> tuple[Path | None, list[str], Path]:
    """One P1 posture-consistent calibration + both quality checks. Returns
    (session_dir if usable else None, problems, session_dir). Never trains on a failure."""
    import calibration_posture as cp
    import phase7_change_b as cb
    session = new_session("_p1")
    cfg = posture_calibration_settings(session, rounds)
    cfg.camera = camera
    print(f"\n[1/3] POSTURE-CONSISTENT CALIBRATION -> {session}")
    code = (runner or cp.run_posture_calibration)(cfg)
    if code != 0 or not (session / cb.CAL_FILENAME).exists():
        return None, [f"calibration not completed (exit code {code})"], session
    print("\n[2/3] QUALITY CHECK (verification report + strict posture/consistency gate)")
    q = cb.post_calibration(session)
    probs = quality_problems(q)
    if q.get("verification_exit_code") != 0 or not q.get("verification_verdict"):
        probs.append(f"verification report could not be produced (exit code {q.get('verification_exit_code')}; "
                     f"see {session / 'verification_console.txt'})")
    g = cp.run_gate_on_session(session)
    print(cp.gate_markdown(g))
    probs += g["problems"]
    return (None if probs else session), probs, session


def calibrate_and_train(camera: int = 0, method: str = "posture", max_attempts: int = 3,
                        ask=input, runner=None, rounds: int = 3) -> Path | None:
    """Calibrate, check, train the session model. Returns the model path or None.
    method='posture' (default, P1) or 'v2' (original workflow, for rollback).
    rounds: 3 (default) or 4 (optional, posture calibration only)."""
    if method == "v2":
        if rounds != 3:
            raise ValueError("the original v2 workflow always uses 3 rounds")
        return calibrate_and_train_v2(camera)
    if method != "posture":
        raise ValueError(f"unknown calibration method {method!r}")
    import phase7_change_b as cb
    for attempt in range(1, max_attempts + 1):
        session, probs, folder = posture_calibrate_once(camera, runner, rounds)
        if session is not None:
            print("\n[3/3] TRAINING the calibration-specific model (fixed B_eye + PolyRidge2 configuration)")
            model = cb.train(session)
            cb.check_session_model(model)
            return model
        print("\nCALIBRATION REJECTED - no model was trained. Reasons:")
        for p in probs:
            print("  -", p)
        print(f"(Data kept for inspection in {folder})")
        if attempt == max_attempts:
            break
        try:
            again = ask(f"Repeat the calibration? [y/N] (attempt {attempt + 1} of {max_attempts}) ")
        except EOFError:
            again = ""
        if again.strip().lower() not in ("y", "yes"):
            break
    return None


def calibrate_and_train_v2(camera: int = 0) -> Path | None:
    """ORIGINAL workflow (calibration_v2), kept unchanged for rollback: --calibration v2."""
    import calibration_v2
    import phase7_change_b as cb
    session = new_session()
    cfg = calibration_settings(session)
    cfg.camera = camera
    print(f"\n[1/3] CALIBRATION -> {session}")
    print("      Sit 50-60 cm from the screen, keep your head still, press SPACE when 'Face OK'.")
    code = calibration_v2.run_calibration(cfg)
    if code != 0 or not (session / cb.CAL_FILENAME).exists():
        print(f"Calibration was not completed (exit code {code}). Nothing was trained.")
        return None
    print("\n[2/3] QUALITY CHECK")
    q = cb.post_calibration(session)
    probs = quality_problems(q)
    if probs:
        print("Calibration rejected: " + "; ".join(probs) + ". Please run the calibration again.")
        return None
    if q.get("incomplete_visits"):
        print(f"WARNING: {len(q['incomplete_visits'])} target visit(s) were incomplete.")
    print("\n[3/3] TRAINING the calibration-specific model (fixed B_eye + PolyRidge2 configuration)")
    model = cb.train(session)
    cb.check_session_model(model)
    return model


def list_sessions() -> list[Path]:
    """Sessions with a trained model, oldest first."""
    if not SESSIONS_DIR.exists():
        return []
    return [d for d in sorted(SESSIONS_DIR.glob("session_*")) if (d / "gaze_model_session.pkl").exists()]


def latest_model() -> Path | None:
    import phase7_change_b as cb
    for d in reversed(list_sessions()):
        m = d / cb.MODEL_FILENAME
        try:
            cb.check_session_model(m)
            return m
        except Exception as exc:  # skip broken/moved sessions
            print(f"Skipping {d.name}: {exc}")
    return None


# Tracking (existing overlay + small extension: Pause/Resume and Exit buttons)

class PausableLogger(gr.GazeLogger):
    """GazeLogger that writes nothing while `paused` is True."""
    paused = False

    def write(self, *args, **kwargs):
        if not self.paused:
            super().write(*args, **kwargs)


def make_app_class():
    import tkinter as tk
    import realtime_gaze_tracking as rgt

    class FinalTrackingApp(rgt.TrackingApp):
        """The Phase 6 control panel + overlay, with Pause/Resume and Exit buttons."""

        def __init__(self, worker, tracker, screen_w, screen_h, show_raw, log_path, logger=None,
                     model_label=""):
            super().__init__(worker, tracker, screen_w, screen_h, show_raw, log_path)
            self.paused, self.logger = False, logger
            self.root.title("Eye tracker - control panel")
            if model_label:
                tk.Label(self.root, text=f"Model: {model_label}", font=("Consolas", 9), fg="#52514e",
                         anchor="w").pack(fill="x", padx=10)
            bar = tk.Frame(self.root)
            bar.pack(fill="x", padx=10, pady=(0, 10))
            self.pause_btn = tk.Button(bar, text="Pause (P)", width=14, command=self.toggle_pause)
            self.pause_btn.pack(side="left")
            tk.Button(bar, text="Exit (Q)", width=14, command=self.quit).pack(side="left", padx=8)
            for k in ("p", "P"):
                self.root.bind(k, lambda e: self.toggle_pause())

        def toggle_pause(self):
            self.paused = not self.paused
            if self.logger is not None:
                self.logger.paused = self.paused
            self.pause_btn.config(text="Resume (P)" if self.paused else "Pause (P)")

        def _tick(self):
            if self.paused:
                self.overlay.update(None, False)          # marker hidden while paused
                if hasattr(self, "show_paused"):          # panel direction/monitor: no gaze while paused
                    self.show_paused()
                self.status.config(text="PAUSED - press Resume or P", fg="#52514e")
                self.root.after(15, self._tick)
                return
            super()._tick()

    return FinalTrackingApp


def run_tracking(model_path: Path, camera: int = 0, alpha: float = 0.3, show_raw: bool = False,
                 duration: float | None = None) -> int:
    import realtime_gaze_tracking as rgt
    import screen_utils
    dpi = screen_utils.enable_dpi_awareness()                # before any window
    sw, sh = screen_utils.get_screen_size()
    try:
        pred = gr.GazePredictor(model_path)
    except gr.ModelLoadError as exc:
        print("ERROR: could not load the model:", exc)
        return 1
    for w in pred.warnings:
        print("WARNING:", w)
    if (sw, sh) != pred.calibration_screen:
        print(f"WARNING: model calibrated on {pred.calibration_screen}, current screen {sw}x{sh}.")
    model_path = Path(model_path).resolve()
    base = model_path.parent if SESSIONS_DIR.resolve() in model_path.parents else FINAL_DIR / "tracking_other_models"
    out = base / f"tracking_{datetime.now():%Y%m%d_%H%M%S}"
    out.mkdir(parents=True, exist_ok=False)
    logger = PausableLogger(out / "tracking_log.csv", pred.feature_names)
    tracker = gr.GazeTracker(pred, sw, sh, gr.EMASmoother(alpha=alpha), hold_s=0.3)
    worker = rgt.CameraWorker(tracker, camera, logger)
    print(f"\nTRACKING with {model_path.name} ({pred.bundle.get('trained_on')}). Screen {sw}x{sh} ({dpi}).")
    print("Use the control panel: Pause/Resume (P), Exit (Q).")
    worker.start()
    app = None
    try:
        App = make_app_class()
        app = App(worker, tracker, sw, sh, show_raw, out / "tracking_log.csv", logger,
                  model_label=f"{model_path.parent.name}/{model_path.name}")
        if duration:
            app.root.after(int(duration * 1000), app.quit)
        app.run()
    finally:
        worker.stop()
        worker.join(timeout=3)
        logger.close()
    rgt.finish_session(out, {"mode": "track", "model": str(model_path.relative_to(P)) if P in model_path.parents
                             else str(model_path), "screen": [sw, sh], "alpha": alpha,
                             "click_through": app.overlay.click_through if app else None,
                             "camera_size": list(worker.camera_size),
                             "worker_error": worker.error})
    return 0


# Final evaluation (existing procedure + comparison with earlier evaluations)

def run_final_evaluation(model_path: Path) -> Path | None:
    import phase7_change_a_analysis as an
    import phase7_change_b as cb
    import phase7_instrumentation as p7
    model_path = Path(model_path).resolve()
    info = cb.check_session_model(model_path)
    out = model_path.parent / "evaluation"
    argv = ["--mode", "evaluate", "--seed", str(EVAL_SEED), "--model", str(model_path)]
    print("\nFINAL EVALUATION:", " ".join(argv))
    with p7.instrumented(results_dir=out) as rgt:
        rgt.main(argv)
    runs = sorted(out.glob("evaluate_*"))
    if not runs:
        return None
    run = runs[-1]
    s = json.loads((run / "summary.json").read_text(encoding="utf-8"))
    if s.get("model") != model_path.name or s.get("seed") != EVAL_SEED:
        raise RuntimeError(f"Evaluation used {s.get('model')} / seed {s.get('seed')}, not the expected model/seed")
    (run / "final_eval_manifest.json").write_text(json.dumps({**info, "argv": argv}, indent=2), encoding="utf-8")
    # Extra head-pose analysis relative to the ORIGINAL Phase 3 calibration (calibration_data_v2.csv).
    # That file is private and not part of the public repository; without it the analysis is skipped.
    # The evaluation itself (tracking_log.csv, summary.json, official metrics) is unaffected.
    if an.CAL_CSV.exists():
        an.analyse(run / "tracking_log.csv", run)
    else:
        print(f"\nNOTE: head-pose analysis skipped: reference calibration {an.CAL_CSV.name} is not available "
              "(private dataset, see README). The evaluation results are unaffected.")
    write_comparison(run, model_path.parent / cb.CAL_FILENAME, s)
    return run


def _historical_evaluations() -> tuple[list[tuple[str, Path, Path]], list[str]]:
    """(available, unavailable) earlier evaluations. An entry is available only if its log,
    summary and calibration file exist (they are private and not in the public repository)."""
    import phase7_change_b as cb
    entries = [("Phase 6 (original model)", cb.PHASE6_EVAL, cb.ORIG_CAL_CSV),
               ("Phase 7 Change A (original model)", cb.CHANGE_A_EVAL, cb.ORIG_CAL_CSV)]
    b_sessions = sorted((cb.CHANGE_B_DIR).glob("session_*/evaluation/evaluate_*"))
    if b_sessions:
        entries.append(("Phase 7 Change B (same-session model)", b_sessions[0], b_sessions[0].parents[1] / cb.CAL_FILENAME))
    else:
        entries.append(("Phase 7 Change B (same-session model)", cb.CHANGE_B_DIR, cb.CHANGE_B_DIR))
    available, unavailable = [], []
    for name, ev, cal in entries:
        ok = (ev / "tracking_log.csv").is_file() and (ev / "summary.json").is_file() and Path(cal).is_file()
        (available if ok else unavailable).append((name, ev, cal) if ok else name)
    return available, unavailable


def earlier_evaluations() -> list[tuple[str, Path, Path]]:
    """The real evaluations recorded before the final application (read-only); only those
    whose files are present."""
    return _historical_evaluations()[0]


def write_comparison(run: Path | None, cal_csv: Path | None, summary: dict | None, out_dir: Path | None = None,
                     stem: str = "final_comparison"):
    """This evaluation (if any) next to the earlier ones (same procedure, same metrics)."""
    import pandas as pd
    import phase7_change_b as cb
    entries, unavailable = _historical_evaluations()
    if unavailable:
        print("NOTE: historical comparison unavailable (files not present in this copy): " + ", ".join(unavailable))
    if run is not None:
        entries.append(("FINAL (this run)", run, cal_csv))
    out_dir = Path(out_dir or run)
    rows = []
    for name, ev, cal in entries:
        r, _, _ = cb.summarise_eval(name, ev, cal)
        sj = json.loads((ev / "summary.json").read_text(encoding="utf-8"))
        r.update(fps=sj.get("mean_fps"), latency_median_ms=sj.get("latency_ms_median"),
                 latency_p95_ms=sj.get("latency_ms_p95"),
                 valid_pct=100 * r["valid_frames"] / r["collect_frames"])
        rows.append(r)
    df = pd.DataFrame(rows)
    df.to_csv(out_dir / f"{stem}.csv", index=False)
    cols = [("smooth_mean_px", "mean px"), ("smooth_median_px", "median px"), ("smooth_rmse_px", "RMSE px"),
            ("smooth_mae_x_px", "X MAE px"), ("smooth_mae_y_px", "Y MAE px"), ("raw_jitter_px", "jitter raw px"),
            ("smooth_jitter_px", "jitter smoothed px"), ("valid_pct", "valid %"), ("fps", "FPS"),
            ("latency_median_ms", "latency median ms"), ("latency_p95_ms", "latency p95 ms")]
    where = f"Evaluation folder: `{run.relative_to(P).as_posix()}`. " if run is not None else "Existing evaluations only. "
    L = ["# Final evaluation" if run is not None else "# Measured live results to date", "", where + "Same procedure in all "
         "evaluations: 13 targets (9 calibrated + 4 novel), 2 rounds, seed 1794580128, 1.2 s settle, 2.0 s "
         "recording; errors over COLLECT frames, unclamped, physical 1920x1080 px.", "",
         "| evaluation | " + " | ".join(c[1] for c in cols) + " | 95 % CI of mean |", "|---" * (len(cols) + 2) + "|"]
    for r in rows:
        L.append(f"| {r['evaluation']} | " + " | ".join(
            "n/a" if r.get(k) is None else f"{r[k]:.1f}" for k, _ in cols)
            + f" | {r['smooth_mean_ci95_low']:.0f}-{r['smooth_mean_ci95_high']:.0f} |")
    if not rows:
        L.append("| (no evaluations available) |" + " |" * (len(cols) + 1))
    names = {r["evaluation"] for r in rows}
    if {"Phase 6 (original model)", "Phase 7 Change A (original model)"} <= names:
        L += ["", "The two original-model evaluations differ by about 46 px with an unchanged model, which shows how "
              "much results vary from session to session. Differences smaller than this, or with overlapping "
              "confidence intervals, should not be read as real improvements."]
    if unavailable:
        L += ["", "Historical comparisons unavailable (their data files are not present in this copy): "
              + ", ".join(unavailable) + "."]
    md_name = "final_evaluation_report.md" if run is not None else f"{stem}.md"
    (out_dir / md_name).write_text("\n".join(L), encoding="utf-8")
    print("\n".join(L))


# CLI

def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--use-last", action="store_true", help="skip calibration; use the latest session model")
    ap.add_argument("--model", default=None, help="track with this model file instead")
    ap.add_argument("--evaluate", action="store_true", help="run the final ground-truth evaluation instead of tracking")
    ap.add_argument("--list", action="store_true", help="list calibration sessions")
    ap.add_argument("--results", action="store_true",
                    help="write final_results/measured_results_to_date.(csv|md) from the existing evaluation logs")
    ap.add_argument("--camera", type=int, default=0)
    ap.add_argument("--alpha", type=float, default=0.3, help="smoothing (validated default 0.3)")
    ap.add_argument("--show-raw", action="store_true")
    ap.add_argument("--duration", type=float, default=None, help="tracking: stop after N seconds")
    ap.add_argument("--calibration", choices=["posture", "v2"], default="posture",
                    help="posture = P1 posture-consistent calibration with strict quality gate (default); "
                         "v2 = original calibration workflow (rollback)")
    ap.add_argument("--calibration-rounds", type=int, choices=list(CALIBRATION_ROUNDS), default=3,
                    help="rounds of the 9-target posture calibration: 3 (validated default) or 4 "
                         "(optional experiment, about 30 s longer)")
    ap.add_argument("--model-type", choices=["polyridge2", "krr"], default="polyridge2",
                    help="polyridge2 = validated default model; krr = EXPERIMENTAL kernel-ridge model "
                         "trained on the same calibration and saved separately (model_options.py)")
    a = ap.parse_args(argv)

    if a.list:
        ss = list_sessions()
        print("\n".join(f"{d.name}" for d in ss) if ss else "No calibration sessions yet.")
        return 0
    if a.results:
        write_comparison(None, None, None, out_dir=FINAL_DIR, stem="measured_results_to_date")
        return 0
    if a.model and a.evaluate:
        ap.error("--evaluate uses a calibration-session model; use --use-last or no option")
    if a.model and a.model_type != "polyridge2":
        ap.error("--model-type selects a calibration-session model; do not combine it with --model")
    if a.model:
        model = Path(a.model)
    elif a.use_last:
        model = latest_model()
        if model is None:
            print("No usable calibration session found. Run without --use-last to calibrate first.")
            return 1
        print(f"Using latest calibration session: {model.parent.name}")
    else:
        if a.calibration == "v2" and a.calibration_rounds != 3:
            ap.error("--calibration-rounds applies to the posture calibration only")
        model = calibrate_and_train(a.camera, method=a.calibration, rounds=a.calibration_rounds)
        if model is None:
            return 1
    if a.model_type != "polyridge2":           # experimental model of the SAME session (separate file)
        import model_options as mo
        model = mo.model_for_session(model, a.model_type)
        print(f"Model type: {a.model_type} (EXPERIMENTAL) -> {model.name}")
    if a.evaluate:
        return 0 if run_final_evaluation(model) else 1
    return run_tracking(model, a.camera, a.alpha, a.show_raw, a.duration)


if __name__ == "__main__":
    sys.exit(main())
