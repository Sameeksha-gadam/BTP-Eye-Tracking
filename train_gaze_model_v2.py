"""
train_gaze_model_v2.py
======================

Phase 5: train and evaluate gaze-regression models on calibration_data_v2.csv.

Design summary (details are written to phase5_results/report.md):
  * 5 feature groups x 5 models = 25 configurations.
  * Every model is an sklearn Pipeline, refitted from scratch inside every
    fold, so scaling and polynomial expansion only ever see training data.
  * Hyperparameters are FIXED in advance (no tuning on test folds).
  * Targets are screen FRACTIONS (target_x_norm, target_y_norm). Errors are
    converted to physical pixels of the 1920x1080 screen.
  * Evaluation A: Leave-One-Target-Out (LOTO): unseen screen positions.
  * Evaluation B: Leave-One-Round-Out (LORO): new visits to known positions.
  * Unbiased estimate of "pick the best of 25": NESTED cross-validation.
    The choice is made inside each outer training set only.
  * Fair baselines: the original protocol is reproduced exactly, and the old
    and new data are compared under the same protocol and units.
  * Sensitivity analysis: flagged samples removed from TRAINING only.

Nothing in the project folder is overwritten except the outputs inside
phase5_results/. An existing phase5_results/gaze_model_v2.pkl is backed up
first. The original calibration_data.csv / gaze_model.pkl are only read.

Usage:
    python train_gaze_model_v2.py
"""

from __future__ import annotations

import hashlib
import json
import shutil
import sys
import time
import warnings
from datetime import datetime
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn
from scipy.spatial import ConvexHull
from sklearn.base import clone
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.model_selection import GroupShuffleSplit, LeaveOneGroupOut
from sklearn.multioutput import MultiOutputRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import PolynomialFeatures, StandardScaler
from sklearn.svm import SVR

import eye_features as ef

PROJECT_DIR = Path(__file__).resolve().parent
OUT = PROJECT_DIR / "phase5_results"
V2_CSV = PROJECT_DIR / "calibration_data_v2.csv"
V2_META = PROJECT_DIR / "calibration_data_v2_meta.json"
ORIG_CSV = PROJECT_DIR / "calibration_data.csv"
FLAGGED_CSV = PROJECT_DIR / "verification_v2" / "table_flagged_samples.csv"
VISITS_CSV = PROJECT_DIR / "verification_v2" / "table_visit_deviation.csv"

# The original calibration.py used tkinter without DPI awareness:
ORIG_LOGICAL_SCREEN = (1536, 864)
LABELS = ["target_x_norm", "target_y_norm"]


# Models: fixed, simple hyperparameters chosen BEFORE seeing any result

def make_models() -> dict:
    return {
        "Linear": Pipeline([("scale", StandardScaler()),
                            ("model", LinearRegression())]),
        "Ridge": Pipeline([("scale", StandardScaler()),
                           ("model", Ridge(alpha=1.0))]),
        "PolyRidge2": Pipeline([("scale", StandardScaler()),
                                ("poly", PolynomialFeatures(degree=2, include_bias=False)),
                                ("scale_poly", StandardScaler()),
                                ("model", Ridge(alpha=1.0))]),
        "RandomForest": Pipeline([("model", RandomForestRegressor(
            n_estimators=200, min_samples_leaf=3, random_state=0, n_jobs=-1))]),
        "SVR": Pipeline([("scale", StandardScaler()),
                         ("model", MultiOutputRegressor(
                             SVR(kernel="rbf", C=1.0, epsilon=0.01, gamma="scale")))]),
    }


MODEL_NOTES = {
    "Linear": "StandardScaler -> ordinary least squares. No regularisation.",
    "Ridge": "StandardScaler -> Ridge (alpha = 1.0). L2 penalty shrinks coefficients; "
             "stabilises correlated features.",
    "PolyRidge2": "StandardScaler -> all degree-2 terms (squares and pairwise products) -> "
                  "StandardScaler -> Ridge (alpha = 1.0). Can bend to fit the sheared grid.",
    "RandomForest": "200 trees, min 3 samples per leaf, no scaling needed. Predicts averages "
                    "of training targets, so it CANNOT predict outside the trained range.",
    "SVR": "StandardScaler -> RBF-kernel SVR per output (C = 1, epsilon = 0.01 screen "
           "fraction, gamma = 'scale'). Far from the training data it falls back towards "
           "the mean, so it also extrapolates poorly.",
}
MODELS = make_models()


def feature_groups_from_meta(meta) -> dict:
    fg = meta["feature_groups"]
    return {
        "A_raw_iris": list(fg["raw_iris"]),
        "B_eye": list(fg["eye"]),
        "C_eye_head": list(fg["eye"]) + list(fg["head"]),
        "D_eye_blend": list(fg["eye"]) + list(fg["blend"]),
        "E_all": list(meta["feature_columns"]),
    }


def leakage_check(groups, df, meta):
    """Features may only come from the metadata's feature list, never from
    labels, ids, timestamps, motion or any other information column."""
    allowed = set(meta["feature_columns"])
    forbidden = set(df.columns) - allowed
    for g, cols in groups.items():
        bad = set(cols) - allowed
        if bad or set(cols) & forbidden:
            raise RuntimeError(f"Leakage risk in {g}: {bad or set(cols) & forbidden}")
        if any(c not in df.columns for c in cols):
            raise RuntimeError(f"{g}: column missing from CSV")
    assert len(groups["E_all"]) == 26, "expected 26 features in E_all"
    return sorted(forbidden)


# Evaluation core

def metrics(true_px: np.ndarray, pred_px: np.ndarray, W: int, H: int) -> dict:
    dx, dy = pred_px[:, 0] - true_px[:, 0], pred_px[:, 1] - true_px[:, 1]
    e = np.hypot(dx, dy)
    return {
        "mae_x_px": float(np.abs(dx).mean()), "mae_y_px": float(np.abs(dy).mean()),
        "euclid_mean_px": float(e.mean()), "euclid_rmse_px": float(np.sqrt((e ** 2).mean())),
        "euclid_median_px": float(np.median(e)),
        "mae_x_norm": float(np.abs(dx).mean() / W), "mae_y_norm": float(np.abs(dy).mean() / H),
    }


class Dataset:
    """Feature table + labels + how to convert screen fractions to physical px."""

    def __init__(self, name, df, true_px, px_scale, W, H):
        self.name, self.df = name, df.reset_index(drop=True)
        self.true_px = np.asarray(true_px, float)
        self.px_scale = np.asarray(px_scale, float)   # fraction -> physical px
        self.W, self.H = W, H

    def subset(self, idx):
        return Dataset(self.name, self.df.iloc[idx], self.true_px[idx], self.px_scale, self.W, self.H)


def get_splits(df, kind):
    col = {"LOTO": "target_id", "LORO": "round_id"}[kind]
    return list(LeaveOneGroupOut().split(df, groups=df[col])), col


def evaluate(ds: Dataset, feats, model_name, kind, train_mask=None, keep_preds=True):
    """Cross-validate one configuration. train_mask (bool per row) can remove
    rows from TRAINING folds only; test folds always keep every sample."""
    X = ds.df[feats].to_numpy(float)
    Y = ds.df[LABELS].to_numpy(float)
    splits, col = get_splits(ds.df, kind)
    fold_rows, pred_parts = [], []
    for k, (tr, te) in enumerate(splits, start=1):
        tr_fit = tr if train_mask is None else tr[train_mask[tr]]
        model = clone(MODELS[model_name])
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            model.fit(X[tr_fit], Y[tr_fit])
        p_te = model.predict(X[te]) * ds.px_scale
        p_tr = model.predict(X[tr_fit]) * ds.px_scale
        m_te = metrics(ds.true_px[te], p_te, ds.W, ds.H)
        m_tr = metrics(ds.true_px[tr_fit], p_tr, ds.W, ds.H)
        fold_rows.append({"fold": k, "held_out": int(ds.df[col].iloc[te[0]]),
                          "n_train": len(tr_fit), "n_test": len(te), **m_te,
                          "train_euclid_mean_px": m_tr["euclid_mean_px"]})
        if keep_preds:
            part = ds.df.iloc[te][["sample_id", "target_id", "round_id", "visit_id"]].copy()
            part["fold"] = k
            part["true_x_px"], part["true_y_px"] = ds.true_px[te, 0], ds.true_px[te, 1]
            part["pred_x_px"], part["pred_y_px"] = p_te[:, 0], p_te[:, 1]
            part["error_px"] = np.hypot(p_te[:, 0] - ds.true_px[te, 0], p_te[:, 1] - ds.true_px[te, 1])
            pred_parts.append(part)
    folds = pd.DataFrame(fold_rows)
    preds = pd.concat(pred_parts, ignore_index=True) if keep_preds else None
    return folds, preds


def summarise(folds: pd.DataFrame, preds: pd.DataFrame | None, W, H) -> dict:
    out = {}
    for m in ("mae_x_px", "mae_y_px", "euclid_mean_px", "euclid_rmse_px", "mae_x_norm",
              "mae_y_norm", "train_euclid_mean_px"):
        out[f"{m}_mean"] = folds[m].mean()
        out[f"{m}_std"] = folds[m].std(ddof=1)
    if preds is not None:
        pooled = metrics(preds[["true_x_px", "true_y_px"]].to_numpy(),
                         preds[["pred_x_px", "pred_y_px"]].to_numpy(), W, H)
        out.update({f"pooled_{k}": v for k, v in pooled.items()})
    out["worst_fold_euclid_px"] = folds.euclid_mean_px.max()
    out["best_fold_euclid_px"] = folds.euclid_mean_px.min()
    return out


def nested_selection(ds: Dataset, groups, kind):
    """
    Unbiased estimate of the whole procedure 'try 25 configurations, keep the
    best'. For each OUTER fold, all 25 configurations are compared using an
    INNER cross-validation of the same kind on the outer TRAINING data only.
    The winner is refitted on the outer training data and scored once on the
    outer test fold, which never influenced the choice.
    """
    rows, preds = [], []
    outer, col = get_splits(ds.df, kind)
    for k, (tr, te) in enumerate(outer, start=1):
        inner = ds.subset(tr)
        scores = {}
        for g, feats in groups.items():
            for m in MODELS:
                f, _ = evaluate(inner, feats, m, kind, keep_preds=False)
                scores[(g, m)] = f.euclid_mean_px.mean()
        (g_best, m_best), s_best = min(scores.items(), key=lambda kv: kv[1])
        X = ds.df[groups[g_best]].to_numpy(float)
        model = clone(MODELS[m_best])
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            model.fit(X[tr], ds.df[LABELS].to_numpy(float)[tr])
        p = model.predict(X[te]) * ds.px_scale
        met = metrics(ds.true_px[te], p, ds.W, ds.H)
        rows.append({"evaluation": kind, "outer_fold": k, "held_out": int(ds.df[col].iloc[te[0]]),
                     "chosen_group": g_best, "chosen_model": m_best,
                     "inner_cv_euclid_px": s_best, **met})
        preds.append(np.hypot(*(p - ds.true_px[te]).T))
    return pd.DataFrame(rows), np.concatenate(preds)


def hull_category(target_xy: dict) -> dict:
    """For LOTO: is the held-out target inside, on, or outside the convex hull
    of the 8 remaining calibration positions?"""
    cats = {}
    for t, p in target_xy.items():
        others = np.array([q for s, q in target_xy.items() if s != t])
        hull = ConvexHull(others)
        dist = (hull.equations[:, :2] @ np.asarray(p) + hull.equations[:, 2]).max()
        cats[t] = ("outside hull -> extrapolation" if dist > 1e-9 else
                   "on hull edge -> interpolation along the edge" if dist > -1e-9 else
                   "inside hull -> interpolation")
    return cats


# Report helpers

def md_table(df: pd.DataFrame, floatfmt="{:.1f}") -> str:
    cols = list(df.columns)
    lines = ["| " + " | ".join(map(str, cols)) + " |", "|" + "---|" * len(cols)]
    for _, r in df.iterrows():
        lines.append("| " + " | ".join(floatfmt.format(v) if isinstance(v, (float, np.floating))
                                       else str(v) for v in r.values) + " |")
    return "\n".join(lines)


def md5(path: Path) -> str:
    return hashlib.md5(path.read_bytes()).hexdigest()


# Main experiment

def main():
    t0 = time.perf_counter()
    OUT.mkdir(exist_ok=True)
    meta = json.loads(V2_META.read_text(encoding="utf-8"))
    df = pd.read_csv(V2_CSV)
    hashes_before = {p.name: md5(p) for p in (V2_CSV, ORIG_CSV, PROJECT_DIR / "gaze_model.pkl")
                     if p.exists()}
    W, H = int(meta["screen_w"]), int(meta["screen_h"])
    groups = feature_groups_from_meta(meta)
    excluded_cols = leakage_check(groups, df, meta)
    print(f"Screen {W}x{H}; {len(df)} samples; groups: "
          + ", ".join(f"{g}({len(c)})" for g, c in groups.items()))
    print("Columns NEVER used as features:", ", ".join(excluded_cols))

    v2 = Dataset("v2", df, df[["target_x_px", "target_y_px"]].to_numpy(float), (W - 1, H - 1), W, H)

    # Original dataset in the same physical-pixel units
    orig = pd.read_csv(ORIG_CSV)
    lw, lh = ORIG_LOGICAL_SCREEN
    scale_phys = W / lw                                 # = 1.25 (also H / lh)
    orig_df = orig.copy()
    orig_df["sample_id"] = np.arange(1, len(orig) + 1)
    orig_df["round_id"] = 0
    orig_df["visit_id"] = orig_df["target_id"]
    orig_df["target_x_norm"] = orig_df.target_x / lw
    orig_df["target_y_norm"] = orig_df.target_y / lh
    orig_ds = Dataset("original", orig_df,
                      orig_df[["target_x", "target_y"]].to_numpy(float) * scale_phys, (W, H), W, H)
    orig_feats = ["iris1_x", "iris1_y", "iris2_x", "iris2_y"]

    # PART 1: original protocol, reproduced exactly
    print("\n[1] Reproducing the original protocol ...")
    gss = GroupShuffleSplit(n_splits=1, test_size=0.33, random_state=42)
    tr_o, te_o = next(gss.split(orig_df, groups=orig_df.target_id))
    tr_v, te_v = next(gss.split(df, groups=df.target_id))
    held_o = sorted(int(t) for t in orig_df.target_id.iloc[te_o].unique())
    held_v = sorted(int(t) for t in df.target_id.iloc[te_v].unique())
    lin = clone(MODELS["Linear"]).fit(orig[orig_feats].iloc[tr_o], orig[["target_x", "target_y"]].iloc[tr_o])
    p_log = lin.predict(orig[orig_feats].iloc[te_o])
    e_log = np.hypot(*(p_log - orig[["target_x", "target_y"]].iloc[te_o].to_numpy()).T)
    reproduced = float(e_log.mean())
    print(f"    original split held out targets {held_o}; reproduced error = {reproduced:.2f} "
          f"logical px (historical 403.83) = {reproduced * scale_phys:.2f} physical px")

    def single_split(ds, feats, model, tr, te):
        m = clone(MODELS[model])
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            m.fit(ds.df[feats].iloc[tr], ds.df[LABELS].iloc[tr])
        p = m.predict(ds.df[feats].iloc[te]) * ds.px_scale
        return metrics(ds.true_px[te], p, ds.W, ds.H)

    # PARTS 2-4: full grid, both evaluations
    print("\n[2] Cross-validating 25 configurations x 2 evaluations ...")
    summary_rows, fold_frames, pred_frames = [], [], []
    for kind in ("LOTO", "LORO"):
        for g, feats in groups.items():
            for m in MODELS:
                folds, preds = evaluate(v2, feats, m, kind)
                tag = {"dataset": "v2", "evaluation": kind, "feature_group": g, "model": m,
                       "n_features": len(feats)}
                summary_rows.append({**tag, **summarise(folds, preds, W, H)})
                fold_frames.append(folds.assign(**tag))
                pred_frames.append(preds.assign(**tag))
    # Original data, LOTO only (it has no rounds)
    for m in MODELS:
        folds, preds = evaluate(orig_ds, orig_feats, m, "LOTO")
        tag = {"dataset": "original", "evaluation": "LOTO", "feature_group": "A_raw_iris(orig)",
               "model": m, "n_features": 4}
        summary_rows.append({**tag, **summarise(folds, preds, W, H)})
        fold_frames.append(folds.assign(**tag))
        pred_frames.append(preds.assign(**tag))

    comp = pd.DataFrame(summary_rows)
    fold_df = pd.concat(fold_frames, ignore_index=True)
    pred_df = pd.concat(pred_frames, ignore_index=True)
    lead = ["dataset", "evaluation", "feature_group", "model", "n_features"]
    fold_df = fold_df[lead + [c for c in fold_df.columns if c not in lead]]
    pred_df = pred_df[lead + [c for c in pred_df.columns if c not in lead]]
    comp.to_csv(OUT / "model_comparison.csv", index=False)
    fold_df.to_csv(OUT / "fold_metrics.csv", index=False)
    pred_df.to_csv(OUT / "fold_predictions.csv", index=False)

    v2c = comp[comp.dataset == "v2"]
    pivot = {k: v2c[v2c.evaluation == k].pivot(index="feature_group", columns="model",
                                                values="euclid_mean_px_mean")[list(MODELS)]
             for k in ("LOTO", "LORO")}

    # Final configuration: chosen by LOTO (primary criterion, fixed in advance)
    loto = v2c[v2c.evaluation == "LOTO"].sort_values("euclid_mean_px_mean")
    best = loto.iloc[0]
    best_g, best_m = best.feature_group, best.model
    loro_best = v2c[v2c.evaluation == "LORO"].sort_values("euclid_mean_px_mean").iloc[0]
    print(f"    lowest LOTO error: {best_g} + {best_m} = {best.euclid_mean_px_mean:.1f} px")
    print(f"    lowest LORO error: {loro_best.feature_group} + {loro_best.model} = "
          f"{loro_best.euclid_mean_px_mean:.1f} px")

    # Protocol-matched baseline comparison
    proto_rows = [
        {"comparison": "Original split (targets 2,6,8 held out), Linear",
         "data / features": "ORIGINAL data, raw iris (historical)",
         "error_logical_px_1536x864": reproduced, "error_physical_px_1920x1080": reproduced * scale_phys},
    ]
    for label, feats_ in (("v2 data, A raw iris", groups["A_raw_iris"]), ("v2 data, B eye", groups["B_eye"])):
        r = single_split(v2, feats_, "Linear", tr_v, te_v)
        proto_rows.append({"comparison": "Original split (targets 2,6,8 held out), Linear",
                           "data / features": label,
                           "error_logical_px_1536x864": r["euclid_mean_px"] / scale_phys,
                           "error_physical_px_1920x1080": r["euclid_mean_px"]})
    r = single_split(v2, groups[best_g], best_m, tr_v, te_v)
    proto_rows.append({"comparison": f"Original split (targets 2,6,8 held out), {best_m}",
                       "data / features": f"v2 data, {best_g}",
                       "error_logical_px_1536x864": r["euclid_mean_px"] / scale_phys,
                       "error_physical_px_1920x1080": r["euclid_mean_px"]})

    def cv_row(dataset, g, m, label):
        r = comp[(comp.dataset == dataset) & (comp.evaluation == "LOTO") &
                 (comp.feature_group == g) & (comp.model == m)].iloc[0]
        return {"comparison": f"LOTO (9 folds), {m}", "data / features": label,
                "error_logical_px_1536x864": r.euclid_mean_px_mean / scale_phys,
                "error_physical_px_1920x1080": r.euclid_mean_px_mean}

    proto_rows += [cv_row("original", "A_raw_iris(orig)", "Linear", "ORIGINAL data, raw iris"),
                   cv_row("v2", "A_raw_iris", "Linear", "v2 data, A raw iris"),
                   cv_row("v2", "B_eye", "Linear", "v2 data, B eye"),
                   cv_row("v2", best_g, best_m, f"v2 data, {best_g}")]
    proto = pd.DataFrame(proto_rows)
    proto.to_csv(OUT / "baseline_protocol_comparison.csv", index=False)

    # Nested CV: unbiased estimate of the selection procedure
    print("\n[3] Nested cross-validation (this takes a few minutes) ...")
    nested_frames, nested_err = [], {}
    for kind in ("LOTO", "LORO"):
        n_df, errs = nested_selection(v2, groups, kind)
        nested_frames.append(n_df)
        nested_err[kind] = errs
        print(f"    nested {kind}: mean error {n_df.euclid_mean_px.mean():.1f} px; choices: "
              + ", ".join(f"{a}+{b}" for a, b in zip(n_df.chosen_group, n_df.chosen_model)))
    nested = pd.concat(nested_frames, ignore_index=True)
    nested.to_csv(OUT / "nested_cv_selection.csv", index=False)

    # Sensitivity: drop flagged samples from TRAINING only
    print("\n[4] Sensitivity analysis (flagged samples removed from training only) ...")
    sens = None
    if FLAGGED_CSV.exists():
        flagged_ids = set(pd.read_csv(FLAGGED_CSV).sample_id)
        mask = ~df.sample_id.isin(flagged_ids).to_numpy()
        srows = []
        for kind in ("LOTO", "LORO"):
            for g, feats in groups.items():
                for m in MODELS:
                    f, _ = evaluate(v2, feats, m, kind, train_mask=mask, keep_preds=False)
                    base = comp[(comp.dataset == "v2") & (comp.evaluation == kind) &
                                (comp.feature_group == g) & (comp.model == m)].iloc[0]
                    srows.append({"evaluation": kind, "feature_group": g, "model": m,
                                  "primary_euclid_px": base.euclid_mean_px_mean,
                                  "flagged_removed_euclid_px": f.euclid_mean_px.mean(),
                                  "change_px": f.euclid_mean_px.mean() - base.euclid_mean_px_mean})
        sens = pd.DataFrame(srows)
        sens.to_csv(OUT / "sensitivity_flagged_removed_from_training.csv", index=False)
        print(f"    {len(flagged_ids)} flagged samples; median change "
              f"{sens.change_px.median():+.1f} px")

    # Per-target (LOTO) and suspicious visits for the final configuration
    target_xy = df.groupby("target_id")[LABELS].first().apply(tuple, axis=1).to_dict()
    cats = hull_category(target_xy)
    sel = pred_df[(pred_df.dataset == "v2") & (pred_df.feature_group == best_g) & (pred_df.model == best_m)]
    raw_sel = pred_df[(pred_df.dataset == "v2") & (pred_df.feature_group == "A_raw_iris") &
                      (pred_df.model == best_m)]
    per_target = (sel[sel.evaluation == "LOTO"].groupby("target_id").error_px.mean().rename("final_config_px")
                  .to_frame()
                  .join(raw_sel[raw_sel.evaluation == "LOTO"].groupby("target_id").error_px.mean()
                        .rename("raw_iris_same_model_px")))
    per_target["position_in_LOTO"] = [cats[t] for t in per_target.index]
    per_target.to_csv(OUT / "per_target_loto_errors.csv")

    vis = None
    if VISITS_CSV.exists():
        vdev = pd.read_csv(VISITS_CSV)[["visit_id", "target_id", "round_id", "max_deviation", "suspicious"]]
        verr = sel.groupby(["evaluation", "visit_id"]).error_px.mean().unstack(0)
        vis = vdev.set_index("visit_id").join(verr).reset_index().sort_values("max_deviation", ascending=False)
        vis.to_csv(OUT / "visit_errors_vs_phase4_flags.csv", index=False)

    # Figures
    print("\n[5] Figures ...")
    import verify_calibration_v2 as viz              # reuse the Phase 4 plot style
    plt = viz._setup_matplotlib()
    from matplotlib.colors import LinearSegmentedColormap
    seq = LinearSegmentedColormap.from_list("seq_blue", ["#e9f1fb", "#9cc1ee", "#2a78d6", "#123f78"])

    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8), constrained_layout=True)
    vmax = max(p.values.max() for p in pivot.values())
    for ax, kind in zip(axes, ("LOTO", "LORO")):
        p = pivot[kind]
        ax.imshow(p.values, cmap=seq, vmin=0, vmax=vmax, aspect="auto")
        ax.set_xticks(range(p.shape[1]), p.columns)
        ax.set_yticks(range(p.shape[0]), p.index)
        ax.grid(False)
        for i in range(p.shape[0]):
            for j in range(p.shape[1]):
                v = p.values[i, j]
                ax.text(j, i, f"{v:.0f}", ha="center", va="center", fontsize=10,
                        color="white" if v > 0.55 * vmax else viz.INK)
        ax.set_title({"LOTO": "A. Leave-One-Target-Out (unseen positions)",
                      "LORO": "B. Leave-One-Round-Out (known positions, new visit)"}[kind])
    fig.suptitle("Mean Euclidean error in physical pixels (lower is better; colour scale shared)",
                 color=viz.INK)
    fig.savefig(OUT / "fig1_error_heatmaps.png", dpi=130)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(10, 4.6), constrained_layout=True)
    x = np.arange(1, 10)
    ax.bar(x - 0.2, per_target.raw_iris_same_model_px, width=0.38, color=viz.ROUND_COLORS[2],
           label=f"A_raw_iris + {best_m}")
    ax.bar(x + 0.2, per_target.final_config_px, width=0.38, color=viz.ROUND_COLORS[1],
           label=f"{best_g} + {best_m}")
    short = {"outside": "corner\n(extrap.)", "on hull": "edge\n(boundary)", "inside": "centre\n(interior)"}
    ax.set_xticks(x, [f"T{t}\n" + next(v for k, v in short.items() if per_target.position_in_LOTO[t].startswith(k))
                      for t in x])
    ax.set_ylabel("mean Euclidean error (px)")
    ax.set_title("Leave-One-Target-Out error for each held-out target")
    ax.legend(loc="upper left")
    ax.grid(axis="x", visible=False)
    fig.savefig(OUT / "fig2_loto_error_per_target.png", dpi=130)
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(14, 4.6), constrained_layout=True)
    for ax, kind in zip(axes, ("LOTO", "LORO")):
        s = sel[sel.evaluation == kind]
        ax.add_patch(plt.Rectangle((0, 0), W, H, fill=False, edgecolor=viz.INK_2, linewidth=1))
        ax.scatter(s.pred_x_px, s.pred_y_px, s=10, color=viz.NEUTRAL, alpha=0.45,
                   edgecolors="none", label="prediction (one sample)")
        mp = s.groupby("target_id")[["pred_x_px", "pred_y_px", "true_x_px", "true_y_px"]].mean()
        for _, r in mp.iterrows():
            ax.plot([r.true_x_px, r.pred_x_px], [r.true_y_px, r.pred_y_px], color=viz.ROUND_COLORS[1],
                    linewidth=1.5)
        ax.scatter(mp.pred_x_px, mp.pred_y_px, s=40, color=viz.ROUND_COLORS[1], zorder=3,
                   label="mean prediction per target")
        ax.scatter(mp.true_x_px, mp.true_y_px, s=90, facecolors="none", edgecolors=viz.INK,
                   linewidths=1.5, zorder=4, label="true target")
        ax.set_xlim(-150, W + 150)
        ax.set_ylim(H + 150, -150)
        ax.set_aspect("equal")
        ax.set_title(f"{kind}: {best_g} + {best_m}")
        ax.set_xlabel("screen x (px)")
        ax.set_ylabel("screen y (px)")
    axes[1].legend(loc="lower center", bbox_to_anchor=(0.5, -0.32), ncol=3)
    fig.suptitle("Predicted gaze points on the 1920 x 1080 screen", color=viz.INK)
    fig.savefig(OUT / "fig3_predictions_on_screen.png", dpi=130)
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(13, 4.4), constrained_layout=True, sharey=True)
    for ax, kind in zip(axes, ("LOTO", "LORO")):
        sub = v2c[(v2c.evaluation == kind) & (v2c.model == best_m)].set_index("feature_group").loc[list(groups)]
        xx = np.arange(len(sub))
        ax.bar(xx - 0.2, sub.mae_x_px_mean, 0.38, color=viz.ROUND_COLORS[1], label="X MAE")
        ax.bar(xx + 0.2, sub.mae_y_px_mean, 0.38, color=viz.ROUND_COLORS[2], label="Y MAE")
        ax.set_xticks(xx, sub.index)
        ax.set_title(f"{kind} ({best_m})")
        ax.grid(axis="x", visible=False)
    axes[0].set_ylabel("mean absolute error (px)")
    axes[0].legend()
    fig.suptitle("Horizontal vs vertical error by feature group", color=viz.INK)
    fig.savefig(OUT / "fig4_x_vs_y_error.png", dpi=130)
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(13, 4.4), constrained_layout=True, sharey=True)
    for ax, kind in zip(axes, ("LOTO", "LORO")):
        sub = v2c[(v2c.evaluation == kind) & (v2c.feature_group == best_g)].set_index("model").loc[list(MODELS)]
        xx = np.arange(len(sub))
        ax.bar(xx - 0.2, sub.train_euclid_mean_px_mean, 0.38, color=viz.NEUTRAL, label="training folds")
        ax.bar(xx + 0.2, sub.euclid_mean_px_mean, 0.38, color=viz.ROUND_COLORS[1], label="held-out fold")
        ax.set_xticks(xx, sub.index)
        ax.set_title(f"{kind} ({best_g})")
        ax.grid(axis="x", visible=False)
    axes[0].set_ylabel("mean Euclidean error (px)")
    axes[0].legend()
    fig.suptitle("Overfitting check: training error vs held-out error", color=viz.INK)
    fig.savefig(OUT / "fig5_train_vs_test.png", dpi=130)
    plt.close(fig)

    # Final model: refit chosen configuration on ALL samples
    print("\n[6] Saving final model ...")
    final = clone(MODELS[best_m])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        final.fit(df[groups[best_g]].to_numpy(float), df[LABELS].to_numpy(float))
    model_path = OUT / "gaze_model_v2.pkl"
    if model_path.exists():
        stamp = datetime.fromtimestamp(model_path.stat().st_mtime).strftime("%Y%m%d_%H%M%S")
        model_path.rename(model_path.with_name(f"gaze_model_v2_{stamp}.pkl"))
    n_loto = nested[nested.evaluation == "LOTO"]
    n_loro = nested[nested.evaluation == "LORO"]
    bundle = {
        "pipeline": final,
        "feature_names": groups[best_g],
        "feature_group": best_g,
        "model_name": best_m,
        "model_description": MODEL_NOTES[best_m],
        "output": "screen fractions [x, y]; pixel = fraction * (screen_size - 1), origin top-left",
        "feature_set_version": meta["feature_set_version"],
        "blink_threshold": ef.BLINK_OPENNESS,
        "trained_on": V2_CSV.name, "trained_on_md5": hashes_before.get(V2_CSV.name),
        "n_training_samples": len(df),
        "calibration_screen": [W, H],
        "selection_rule": "lowest mean LOTO Euclidean error among 25 configurations",
        "cv_estimates_px": {
            "LOTO_selected_config (optimistic: also used for selection)": float(best.euclid_mean_px_mean),
            "LOTO_nested (unbiased for the selection procedure)": float(n_loto.euclid_mean_px.mean()),
            "LORO_selected_config": float(v2c[(v2c.evaluation == "LORO") & (v2c.feature_group == best_g) &
                                             (v2c.model == best_m)].euclid_mean_px_mean.iloc[0]),
            "LORO_nested": float(n_loro.euclid_mean_px.mean()),
        },
        "sklearn_version": sklearn.__version__,
        "created": datetime.now().isoformat(timespec="seconds"),
    }
    joblib.dump(bundle, model_path)
    cfg = {k: v for k, v in bundle.items() if k != "pipeline"}
    (OUT / "gaze_model_v2_config.json").write_text(json.dumps(cfg, indent=2), encoding="utf-8")

    # Report
    print("\n[7] Writing report ...")
    write_report(meta, df, groups, comp, v2c, pivot, proto, nested, sens, per_target, vis,
                 best, loro_best, reproduced, held_o, held_v, excluded_cols, W, H, scale_phys)

    shutil.copy2(Path(__file__), OUT / "train_gaze_model_v2_snapshot.py")
    hashes_after = {p.name: md5(p) for p in (V2_CSV, ORIG_CSV, PROJECT_DIR / "gaze_model.pkl") if p.exists()}
    assert hashes_before == hashes_after, "An input file changed!"
    print("Input files unchanged (MD5 verified):", ", ".join(hashes_after))
    print(f"Done in {time.perf_counter() - t0:.0f} s. Results in {OUT}")


def write_report(meta, df, groups, comp, v2c, pivot, proto, nested, sens, per_target, vis,
                 best, loro_best, reproduced, held_o, held_v, excluded_cols, W, H, scale_phys):
    L = []
    a = L.append
    best_g, best_m = best.feature_group, best.model

    def cell(kind, g, m, col="euclid_mean_px_mean"):
        return float(v2c[(v2c.evaluation == kind) & (v2c.feature_group == g) & (v2c.model == m)][col].iloc[0])

    a("# Phase 5 - Gaze model training and evaluation\n")
    a(f"Generated {datetime.now():%Y-%m-%d %H:%M} by `train_gaze_model_v2.py` "
      "(snapshot: `train_gaze_model_v2_snapshot.py`). All numbers below are computed by the "
      "script; nothing is typed in by hand.\n")

    a("## 1. Data and set-up")
    a(f"- Dataset: `calibration_data_v2.csv`, {len(df)} samples = 9 targets x 3 rounds x 10 samples "
      f"(27 visits). Screen {W} x {H} physical px (from metadata).")
    a("- Labels: `target_x_norm`, `target_y_norm` (screen fractions). Predictions are converted to "
      f"pixels as fraction x (size - 1) and compared with the saved pixel labels.")
    a("- Feature groups (from `calibration_data_v2_meta.json`):")
    for g, c in groups.items():
        a(f"  - **{g}** ({len(c)}): {', '.join(c)}")
    a(f"- Never used as features (leakage check enforced in code): {', '.join(excluded_cols)}.")
    a("- Models (hyperparameters fixed BEFORE any evaluation, no tuning):")
    for m, n in MODEL_NOTES.items():
        a(f"  - **{m}**: {n}")
    a("- Every pipeline is cloned and refitted inside every fold, so scaling and polynomial "
      "expansion are fitted on training data only.\n")

    a("## 2. Evaluation protocols")
    a("- **A. Leave-One-Target-Out (LOTO, 9 folds)**: all 30 samples of one target are held out, the "
      "model is trained on the other 8 targets. This measures prediction at a screen position the model "
      "has never seen.")
    a("  - **Interpolation vs extrapolation.** The 8 remaining targets span a region (their convex hull). "
      "Predicting the centre target (T5) is *interpolation inside* that region. Edge targets (T2, T4, T6, T8) "
      "lie on its boundary, between two remaining targets. A held-out **corner** (T1, T3, T7, T9) "
      "lies *outside* the region, so the model must **extrapolate**: it has never seen eye features that "
      "extreme. Tree and kernel models (Random Forest, RBF-SVR) cannot extrapolate by construction; "
      "linear models extrapolate along a straight line, which is only correct if the relationship stays linear.")
    a("- **B. Leave-One-Round-Out (LORO, 3 folds)**: train on two rounds and test on the third. Every test "
      "position was seen during training, but on a *different visit*. This measures consistency across "
      "repeated looks at the same calibrated points **within this one session**. It does NOT measure a "
      "new session (new seating, lighting, or day).")
    a("- Random sample-level splits are NOT used. Phase 4 showed that samples within a visit are strongly "
      "correlated (about 27 effective observations), so random splits would leak near-copies into the test set.")
    a("- **Selection bias.** Choosing the best of 25 configurations by its test-fold score and then "
      "quoting that score is optimistic. So the whole procedure 'choose the best of 25' is also evaluated "
      "with **nested cross-validation**: inside each outer fold, the choice uses only an inner CV on the "
      "outer training data (LOTO inside LOTO, LORO inside LORO).\n")

    a("## 3. Fair comparison with the original 403.83 px baseline")
    a(f"- Original script: ONE `GroupShuffleSplit(test_size=0.33, random_state=42)` by `target_id` -> held-out "
      f"targets {held_o} (v2 data gets the same split: {held_v}). StandardScaler + LinearRegression on 4 raw iris "
      "pixels; mean Euclidean error on the 90 held-out samples.")
    a(f"- Labels were in **1536 x 864 logical px** (tkinter without DPI awareness at 125 % scaling). "
      f"Physical = logical x {scale_phys:.2f}. Reproduced here: **{reproduced:.2f} logical px = "
      f"{reproduced * scale_phys:.1f} physical px**.")
    a("- Because a single 3-target split has very high variance, LOTO over all 9 targets is the main "
      "like-for-like comparison.\n")
    a(md_table(proto.rename(columns={"error_logical_px_1536x864": "error (1536x864 px)",
                                     "error_physical_px_1920x1080": "error (1920x1080 px)"})))
    a("")

    a("## 4. Results: all 25 configurations")
    for kind in ("LOTO", "LORO"):
        a(f"\n### {kind}: mean Euclidean error (px), mean over folds")
        p = pivot[kind].round(1).reset_index()
        a(md_table(p))
        sub = v2c[v2c.evaluation == kind].sort_values("euclid_mean_px_mean").head(5)
        a(f"\nTop 5 in {kind} (fold mean +/- std; X / Y MAE; RMSE; normalised X / Y MAE):\n")
        t = pd.DataFrame({
            "feature_group": sub.feature_group, "model": sub.model,
            "euclid px": [f"{m:.1f} +/- {s:.1f}" for m, s in zip(sub.euclid_mean_px_mean, sub.euclid_mean_px_std)],
            "X MAE px": sub.mae_x_px_mean.round(1), "Y MAE px": sub.mae_y_px_mean.round(1),
            "RMSE px": sub.euclid_rmse_px_mean.round(1),
            "X MAE / width": sub.mae_x_norm_mean.map("{:.3f}".format),
            "Y MAE / height": sub.mae_y_norm_mean.map("{:.3f}".format),
            "train px": sub.train_euclid_mean_px_mean.round(1)})
        a(md_table(t))
    a("\nFull metrics for every configuration: `model_comparison.csv`; per fold: `fold_metrics.csv`; "
      "every prediction: `fold_predictions.csv`.\n")

    a("## 5. Unbiased estimate of the selection procedure (nested CV)")
    for kind in ("LOTO", "LORO"):
        n = nested[nested.evaluation == kind]
        best_single = v2c[v2c.evaluation == kind].euclid_mean_px_mean.min()
        a(f"- **{kind}**: nested estimate **{n.euclid_mean_px.mean():.1f} +/- {n.euclid_mean_px.std(ddof=1):.1f} px** "
          f"(X MAE {n.mae_x_px.mean():.1f}, Y MAE {n.mae_y_px.mean():.1f}), compared with the optimistic "
          f"best single configuration {best_single:.1f} px.")
    a("\nConfiguration chosen inside each outer fold:\n")
    a(md_table(nested[["evaluation", "outer_fold", "held_out", "chosen_group", "chosen_model",
                       "inner_cv_euclid_px", "euclid_mean_px", "mae_x_px", "mae_y_px"]]))
    a("")

    a("## 6. Analysis")
    m = best_m
    a(f"Comparisons use the model of the final configuration (**{m}**) unless stated otherwise.\n")
    a("**6.1 Raw iris vs eye-relative features.**")
    for kind in ("LOTO", "LORO"):
        a(f"- {kind}: A_raw_iris {cell(kind, 'A_raw_iris', m):.1f} px vs B_eye {cell(kind, 'B_eye', m):.1f} px "
          f"(best model per group: A {v2c[(v2c.evaluation == kind) & (v2c.feature_group == 'A_raw_iris')].euclid_mean_px_mean.min():.1f}, "
          f"B {v2c[(v2c.evaluation == kind) & (v2c.feature_group == 'B_eye')].euclid_mean_px_mean.min():.1f}).")
    a("\n**6.2 Do head features help?** (C_eye_head minus B_eye; negative = improvement)")
    for kind in ("LOTO", "LORO"):
        a(f"- {kind}: " + ", ".join(f"{mm} {cell(kind, 'C_eye_head', mm) - cell(kind, 'B_eye', mm):+.1f}"
                                    for mm in MODELS))
    a("\n**6.3 Do blendshapes help?** (D_eye_blend minus B_eye; negative = improvement)")
    for kind in ("LOTO", "LORO"):
        a(f"- {kind}: " + ", ".join(f"{mm} {cell(kind, 'D_eye_blend', mm) - cell(kind, 'B_eye', mm):+.1f}"
                                    for mm in MODELS))
    a("\n**6.4 Horizontal vs vertical accuracy** (final configuration):")
    for kind in ("LOTO", "LORO"):
        mx, my = cell(kind, best_g, m, "mae_x_px_mean"), cell(kind, best_g, m, "mae_y_px_mean")
        a(f"- {kind}: X MAE {mx:.1f} px ({mx / W:.1%} of width, {mx / (0.4 * (W - 1)):.0%} of target spacing); "
          f"Y MAE {my:.1f} px ({my / H:.1%} of height, {my / (0.4 * (H - 1)):.0%} of target spacing).")
    a("\n**6.5 Per-target LOTO errors** (shows the cost of extrapolation):\n")
    a(md_table(per_target.reset_index().rename(columns={"index": "target_id"})))
    if vis is not None:
        a("\n**6.6 Phase 4 suspicious visits** - mean error of the final configuration on each visit "
          "(each visit is in exactly one test fold):\n")
        a(md_table(vis.rename(columns={"max_deviation": "phase4_deviation"})))
        s_l = vis[vis.suspicious]
        a(f"\nMedian visit error: LORO {vis.LORO.median():.1f} px; suspicious visits' mean "
          f"{s_l.LORO.mean():.1f} px. LOTO: median {vis.LOTO.median():.1f}, suspicious mean "
          f"{s_l.LOTO.mean():.1f} px.")
    if sens is not None:
        a("\n**6.7 Sensitivity analysis (NOT the primary result).** The 15 flagged samples were removed "
          "from TRAINING folds only; test folds were unchanged. Change in mean error (negative = better):\n")
        sp = sens.pivot_table(index=["evaluation", "feature_group"], columns="model", values="change_px").round(1)
        a(md_table(sp.reset_index()))
        a(f"\nMedian change over all 50 runs: {sens.change_px.median():+.1f} px; largest improvement "
          f"{sens.change_px.min():+.1f} px; largest deterioration {sens.change_px.max():+.1f} px.")
    a("\n**6.8 Overfitting check** (training-fold error vs held-out error, final feature group):\n")
    tv = v2c[v2c.feature_group == best_g][["evaluation", "model", "train_euclid_mean_px_mean",
                                           "euclid_mean_px_mean"]].copy()
    tv["ratio test/train"] = tv.euclid_mean_px_mean / tv.train_euclid_mean_px_mean
    a(md_table(tv.rename(columns={"train_euclid_mean_px_mean": "train px", "euclid_mean_px_mean": "test px"})))

    a("\n## 7. Final model")
    a(f"- Selection rule (fixed in advance): lowest mean LOTO error, because the real-time cursor must work "
      f"at positions that were not calibrated. Chosen: **{best_g} + {best_m}** "
      f"({best.euclid_mean_px_mean:.1f} px LOTO, optimistic because the same folds chose it).")
    a(f"- Honest expectation for unseen positions: the **nested LOTO estimate** in Section 5.")
    a(f"- Refitted on all {len(df)} samples. Saved as `gaze_model_v2.pkl` (pipeline + feature names + "
      "metadata) and `gaze_model_v2_config.json`. It predicts screen fractions, so the real-time program "
      "multiplies by the current screen size instead of hard-coding it.")
    a(f"- Lowest LORO error was {loro_best.feature_group} + {loro_best.model} ({loro_best.euclid_mean_px_mean:.1f} px).")

    a("\n## 8. Limitations")
    a("1. One user, one session, 9 positions. LORO is within-session only; a new session may be worse, "
      "because seating, lighting and head position change. This is untested.")
    a("2. With 9 positions, LOTO has only 9 folds, each testing one position; fold-to-fold variation is large "
      "(see the std values), and 4 of 9 folds are pure extrapolation.")
    a("3. Accuracy between the calibrated points is only measured indirectly (LOTO edge and centre folds).")
    a("4. Hyperparameters were fixed, not tuned. Tuning could change the ranking but would need more data "
      "to do without overfitting the folds.")
    a("5. Head features were nearly constant during calibration, so their benefit under real head "
      "movement cannot be judged from this data.")
    (OUT / "report.md").write_text("\n".join(L), encoding="utf-8")


if __name__ == "__main__":
    sys.exit(main())
