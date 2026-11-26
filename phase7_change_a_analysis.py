"""
phase7_change_a_analysis.py
===========================

Phase 7 - Change A analysis of an INSTRUMENTED evaluation log
(written by phase7_instrumentation.py). Read-only on its input.

  1. Frame accounting: COLLECT frames, valid frames, steady-fixation frames,
     and how many were excluded for which reason.
  2. Accuracy metrics (raw and smoothed; all / calibrated / novel targets)
     for (a) ALL valid frames: identical definition to the Phase 6 report;
     (b) STEADY-fixation frames: calibration_v2.check_sample == "ok", using
     the calibration thresholds.
  3. Head position/pose and motion vs gaze error (visit level and frame level).

Usage:
    python phase7_change_a_analysis.py --log phase7_results/change_a/evaluate_<ts>/tracking_log.csv
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import pearsonr, spearmanr

import eye_features as ef
from phase7_instrumentation import EXTRA_COLUMNS, HEAD_COLUMNS, MOTION_COLUMNS

CAL_CSV = ef.PROJECT_DIR / "calibration_data_v2.csv"

# Visit-level pairs: (error component, head variable). Chosen BEFORE seeing data
# from geometry: horizontal error <-> horizontal head variables, vertical <-> vertical.
PAIRS = [("dx", "face_x"), ("dx", "head_yaw"), ("dx", "head_roll"),
         ("dy", "face_y"), ("dy", "head_pitch"), ("dy", "face_scale")]


def error_metrics(sub: pd.DataFrame, kind: str, W: int, H: int) -> dict:
    """Same formulas as realtime_gaze_tracking.analyse_evaluation."""
    dx = sub[f"{kind}_x_px"] - sub.target_x_px
    dy = sub[f"{kind}_y_px"] - sub.target_y_px
    e = np.hypot(dx, dy)
    if len(sub) == 0:
        return {"n": 0}
    return {"n": int(len(sub)), "mae_x_px": float(dx.abs().mean()), "mae_y_px": float(dy.abs().mean()),
            "euclid_mean_px": float(e.mean()), "euclid_median_px": float(e.median()),
            "euclid_rmse_px": float(np.sqrt((e ** 2).mean())),
            "mae_x_norm": float(dx.abs().mean() / W), "mae_y_norm": float(dy.abs().mean() / H)}


def jitter_and_bias(sub: pd.DataFrame, kind: str) -> dict:
    jit = []
    for _, g in sub.groupby("visit_id"):
        if len(g) > 2:
            d = np.hypot(g[f"{kind}_x_px"] - g[f"{kind}_x_px"].mean(), g[f"{kind}_y_px"] - g[f"{kind}_y_px"].mean())
            jit.append(np.sqrt((d ** 2).mean()))
    vm = sub.groupby("visit_id")[[f"{kind}_x_px", f"{kind}_y_px", "target_x_px", "target_y_px"]].mean()
    bias = np.hypot(vm[f"{kind}_x_px"] - vm.target_x_px, vm[f"{kind}_y_px"] - vm.target_y_px)
    return {"jitter_rms_px_median_over_visits": float(np.median(jit)) if jit else math.nan,
            "visit_mean_error_px": float(bias.mean()) if len(bias) else math.nan,
            "visits_with_frames": int(sub.visit_id.nunique())}


def subset_metrics(sub: pd.DataFrame, W: int, H: int) -> dict:
    out = {}
    for kind in ("raw", "smooth"):
        out[kind] = {"all": error_metrics(sub, kind, W, H)}
        for t in ("calibrated", "novel"):
            out[kind][t] = error_metrics(sub[sub.target_type == t], kind, W, H)
        out[kind].update(jitter_and_bias(sub, kind))
    return out


def frame_accounting(collect: pd.DataFrame) -> dict:
    valid = collect[collect.valid.astype(bool)]
    steady = valid[valid.motion_verdict == "ok"]
    return {
        "collect_frames": int(len(collect)),
        "valid_frames": int(len(valid)),
        "invalid_frames": int(len(collect) - len(valid)),
        "invalid_by_status": {k: int(v) for k, v in collect[~collect.valid.astype(bool)].status.value_counts().items()},
        "steady_frames_included": int(len(steady)),
        "valid_frames_excluded_from_steady": int(len(valid) - len(steady)),
        "excluded_by_reason": {k: int(v) for k, v in
                               valid[valid.motion_verdict != "ok"].motion_verdict.value_counts().items()},
        "steady_fraction_of_valid": float(len(steady) / len(valid)) if len(valid) else math.nan,
    }


def head_vs_error(valid: pd.DataFrame, cal: pd.DataFrame):
    """Visit-level table and correlations. Head deviations are measured from
    the CALIBRATION mean posture, because the model was fitted at that posture."""
    ref = cal[HEAD_COLUMNS].mean()
    v = valid.groupby("visit_id").agg(
        target_id=("target_id", "first"), target_type=("target_type", "first"), round_id=("round_id", "first"),
        n=("smooth_x_px", "size"),
        dx=("smooth_x_px", lambda s: (s - valid.loc[s.index, "target_x_px"]).mean()),
        dy=("smooth_y_px", lambda s: (s - valid.loc[s.index, "target_y_px"]).mean()),
        **{c: (c, "mean") for c in HEAD_COLUMNS + MOTION_COLUMNS})
    v["error"] = np.hypot(v.dx, v.dy)
    for c in HEAD_COLUMNS:
        v[f"{c}_dev_from_cal"] = v[c] - ref[c]
    rows = []
    for res, var in PAIRS + [("error", c) for c in MOTION_COLUMNS]:
        x = v[f"{var}_dev_from_cal"] if var in HEAD_COLUMNS else v[var]
        ok = x.notna() & v[res].notna()
        if ok.sum() < 4 or x[ok].std() == 0:
            continue
        pr, sr = pearsonr(x[ok], v[res][ok]), spearmanr(x[ok], v[res][ok])
        rows.append({"error_component": res, "variable": var + ("_dev_from_cal" if var in HEAD_COLUMNS else "_mean"),
                     "n_visits": int(ok.sum()), "pearson_r": pr[0], "pearson_p": pr[1],
                     "spearman_rho": sr[0], "spearman_p": sr[1],
                     "slope_px_per_unit": float(np.polyfit(x[ok], v[res][ok], 1)[0])})
    cols = ["error_component", "variable", "n_visits", "pearson_r", "pearson_p", "spearman_rho",
            "spearman_p", "slope_px_per_unit"]
    return v.reset_index(), pd.DataFrame(rows, columns=cols), ref   # empty-safe (e.g. aborted session)


def frame_level_motion(valid: pd.DataFrame) -> pd.DataFrame:
    e = np.hypot(valid.smooth_x_px - valid.target_x_px, valid.smooth_y_px - valid.target_y_px)
    g = valid.assign(error=e).groupby("motion_verdict").error.agg(["size", "mean", "median"])
    return g.rename(columns={"size": "frames", "mean": "mean_error_px", "median": "median_error_px"}).reset_index()


def figures(out_dir: Path, metrics: dict, visits: pd.DataFrame, corr: pd.DataFrame, valid: pd.DataFrame,
            ref: pd.Series, cal: pd.DataFrame):
    import verify_calibration_v2 as viz
    plt = viz._setup_matplotlib()

    fig, ax = plt.subplots(figsize=(7.5, 4.2), constrained_layout=True)
    labels = ["all valid frames", "steady-fixation frames"]
    for i, (kind, col) in enumerate((("raw", "#eb6834"), ("smooth", "#2a78d6"))):
        vals = [metrics["all_valid"][kind]["all"].get("euclid_mean_px", np.nan),
                metrics["steady"][kind]["all"].get("euclid_mean_px", np.nan)]
        xs = np.arange(2) + (i - 0.5) * 0.38
        ax.bar(xs, vals, 0.36, color=col, label=kind)
        for x, v in zip(xs, vals):
            if np.isfinite(v):
                ax.text(x, v + 3, f"{v:.0f}", ha="center", fontsize=9)
    ns = [metrics["frame_accounting"]["valid_frames"], metrics["frame_accounting"]["steady_frames_included"]]
    ax.set_xticks(range(2), [f"{l}\n(n = {n})" for l, n in zip(labels, ns)])
    ax.set_ylabel("mean Euclidean error (px)")
    ax.set_title("Gaze error: all valid frames vs steady-fixation frames")
    ax.legend()
    ax.grid(axis="x", visible=False)
    fig.savefig(out_dir / "fig_a1_all_vs_steady.png", dpi=130)
    plt.close(fig)

    fig, axes = plt.subplots(2, 3, figsize=(13, 7), constrained_layout=True)
    for ax, (res, var) in zip(axes.ravel(), PAIRS):
        x = visits[f"{var}_dev_from_cal"]
        ax.scatter(x, visits[res], s=35, color=viz.ROUND_COLORS[1])
        row = corr[(corr.error_component == res) & (corr.variable == f"{var}_dev_from_cal")]
        if len(row):
            r = row.iloc[0]
            s, i = np.polyfit(x, visits[res], 1)
            xs = np.linspace(x.min(), x.max(), 10)
            ax.plot(xs, s * xs + i, color=viz.INK_2, linewidth=1.2)
            ax.set_title(f"{res} vs {var}: r = {r.pearson_r:.2f} (p = {r.pearson_p:.2f}), "
                         f"rho = {r.spearman_rho:.2f}", fontsize=9)
        ax.axvline(0, color=viz.GRID, linewidth=1)
        ax.set_xlabel(f"{var} - calibration mean")
        ax.set_ylabel(f"visit mean {res} (px)")
    fig.suptitle(f"Head position/pose vs gaze error, one dot per visit (n = {len(visits)}); exploratory",
                 color=viz.INK)
    fig.savefig(out_dir / "fig_a2_head_vs_error.png", dpi=130)
    plt.close(fig)

    fig, axes = plt.subplots(4, 1, figsize=(12, 9), sharex=True, constrained_layout=True)
    e = np.hypot(valid.smooth_x_px - valid.target_x_px, valid.smooth_y_px - valid.target_y_px)
    steady = valid.motion_verdict == "ok"
    axes[0].scatter(valid.time_s[steady], e[steady], s=5, color=viz.ROUND_COLORS[1], label="steady")
    axes[0].scatter(valid.time_s[~steady], e[~steady], s=5, color=viz.ROUND_COLORS[2], label="not steady")
    axes[0].set_title("smoothed gaze error (px), COLLECT frames", loc="left")
    axes[0].legend(loc="upper right", ncol=2)
    for ax, cols, title in ((axes[1], ["face_y", "face_x"], "face position (fraction of image)"),
                            (axes[2], ["face_scale"], "face_scale (bigger = closer)"),
                            (axes[3], ["head_yaw", "head_pitch"], "head rotation (deg)")):
        for c, colr in zip(cols, (viz.ROUND_COLORS[1], viz.ROUND_COLORS[2])):
            ax.scatter(valid.time_s, valid[c], s=4, color=colr, label=c)
            ax.axhspan(cal[c].min(), cal[c].max(), color=colr, alpha=0.08)
            ax.axhline(ref[c], color=colr, linestyle="--", linewidth=1)
        ax.set_title(title + " (dashed = calibration mean, band = calibration range)", loc="left")
        ax.legend(loc="upper right", ncol=2)
    axes[3].set_xlabel("time since first logged frame (s)")
    fig.savefig(out_dir / "fig_a3_session_timeline.png", dpi=130)
    plt.close(fig)


def analyse(log_csv: Path, out_dir: Path | None = None, screen: tuple[int, int] | None = None,
            cal_csv: Path = CAL_CSV) -> dict:
    log_csv = Path(log_csv)
    out_dir = Path(out_dir or log_csv.parent)
    df = pd.read_csv(log_csv)
    missing = [c for c in EXTRA_COLUMNS + ["phase", "target_id"] if c not in df.columns]
    if missing:
        raise ValueError(f"{log_csv} is not an instrumented evaluation log; missing columns: {missing}")
    if screen is None:
        summ = log_csv.parent / "summary.json"
        screen = tuple(json.loads(summ.read_text())["screen"]) if summ.exists() else (1920, 1080)
    W, H = screen
    cal = pd.read_csv(cal_csv)

    collect = df[df.phase == "collect"].copy()
    collect["steady"] = collect.motion_verdict == "ok"
    valid = collect[collect.valid.astype(bool)]
    steady = valid[valid.motion_verdict == "ok"]

    metrics = {"screen": [W, H], "frame_accounting": frame_accounting(collect),
               "all_valid": subset_metrics(valid, W, H), "steady": subset_metrics(steady, W, H)}
    visits, corr, ref = head_vs_error(valid, cal)
    motion_tbl = frame_level_motion(valid)

    (out_dir / "change_a_metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    visits.to_csv(out_dir / "change_a_visit_head_vs_error.csv", index=False)
    corr.to_csv(out_dir / "change_a_head_error_correlations.csv", index=False)
    motion_tbl.to_csv(out_dir / "change_a_error_by_motion_verdict.csv", index=False)
    rows = []
    for subset in ("all_valid", "steady"):
        for kind in ("raw", "smooth"):
            for grp in ("all", "calibrated", "novel"):
                m = metrics[subset][kind][grp]
                rows.append({"subset": subset, "prediction": kind, "targets": grp, **m})
    pd.DataFrame(rows).to_csv(out_dir / "change_a_metrics_table.csv", index=False)
    figures(out_dir, metrics, visits, corr, valid, ref, cal)

    fa = metrics["frame_accounting"]
    L = ["# Change A - instrumented evaluation analysis", "",
         f"Log: `{log_csv.name}` in `{log_csv.parent.name}`. Screen {W} x {H}. Steady-fixation rule = "
         "`calibration_v2.check_sample` with the calibration thresholds (face_speed <= 0.6 inter-eye "
         "distances/s, head_speed <= 20 deg/s, eye_speed <= 0.6 /s; MotionMonitor 0.25 s window).", "",
         "## Frame accounting (COLLECT phase only)",
         f"- COLLECT frames: {fa['collect_frames']}; valid: {fa['valid_frames']}; invalid: {fa['invalid_frames']} "
         f"{fa['invalid_by_status']}",
         f"- Steady-fixation frames INCLUDED: {fa['steady_frames_included']} "
         f"({fa['steady_fraction_of_valid']:.1%} of valid); valid frames EXCLUDED: "
         f"{fa['valid_frames_excluded_from_steady']} {fa['excluded_by_reason']}", "",
         "## Accuracy", "",
         "| subset | prediction | targets | n | mean px | median px | RMSE px | X MAE px | Y MAE px |",
         "|---|---|---|---|---|---|---|---|---|"]
    for r in rows:
        if r.get("n", 0):
            L.append(f"| {r['subset']} | {r['prediction']} | {r['targets']} | {r['n']} | {r['euclid_mean_px']:.1f} | "
                     f"{r['euclid_median_px']:.1f} | {r['euclid_rmse_px']:.1f} | {r['mae_x_px']:.1f} | {r['mae_y_px']:.1f} |")
    for subset in ("all_valid", "steady"):
        m = metrics[subset]
        L.append(f"\n- {subset}: jitter raw {m['raw']['jitter_rms_px_median_over_visits']:.1f} px, smoothed "
                 f"{m['smooth']['jitter_rms_px_median_over_visits']:.1f} px; error of per-visit average gaze "
                 f"(smoothed) {m['smooth']['visit_mean_error_px']:.1f} px over {m['smooth']['visits_with_frames']} visits.")
    L += ["", "## Error by motion verdict (valid frames, smoothed)", "```",
          motion_tbl.to_string(index=False, float_format=lambda v: f"{v:.1f}"), "```", "",
          "## Head position/pose vs error (visit level, exploratory)",
          f"Deviations are from the calibration mean posture ({', '.join(f'{k} {v:.3f}' for k, v in ref.items())}). "
          f"n = {len(visits)} visits; {len(corr)} correlations were tested, so a single p < 0.05 can occur "
          "by chance.", "```",
          corr.to_string(index=False, float_format=lambda v: f"{v:.3f}"), "```", "",
          "Files: `change_a_metrics.json`, `change_a_metrics_table.csv`, `change_a_visit_head_vs_error.csv`, "
          "`change_a_head_error_correlations.csv`, `change_a_error_by_motion_verdict.csv`, "
          "`fig_a1_all_vs_steady.png`, `fig_a2_head_vs_error.png`, `fig_a3_session_timeline.png`."]
    (out_dir / "change_a_report.md").write_text("\n".join(L), encoding="utf-8")
    print("\n".join(L))
    return metrics


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--log", required=True)
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    analyse(Path(a.log), Path(a.out) if a.out else None)
