"""
verify_calibration_v2.py
========================

Phase 4: verification and analysis of calibration_data_v2.csv.

READ-ONLY with respect to the dataset: nothing is deleted, filtered or
rewritten. Suspicious samples are only FLAGGED. No ML model is trained here.

Outputs (folder verification_v2/ by default):
    report.md                       concise human-readable report and verdict
    01_eye_features_by_target.png   distributions of eye features per target
    02_feature_space_grid.png       do the 9 targets form a 3x3 grid in feature space?
    03_correlation_with_targets.png feature correlation with screen X and Y
    04_round_consistency.png        same target, three rounds: same pattern?
    05_session_timeline.png         eye / head signals over the session
    table_overall_stats.csv         mean/std/min/max of every column
    table_stats_by_target.csv       per-target mean/std of every feature
    table_stats_by_round.csv        per-round mean/std of every feature
    table_feature_quality.csv       correlation, eta^2, Fisher ratio per feature
    table_target_separation.csv     pairwise target separation (eye features)
    table_flagged_samples.csv       outliers / suspicious samples (NOT removed)

Usage:
    python verify_calibration_v2.py
    python verify_calibration_v2.py --csv calibration_data_v2.csv --out verification_v2
"""

from __future__ import annotations

import argparse
import json
import sys
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd

import eye_features as ef

PROJECT_DIR = Path(__file__).resolve().parent

# Plot styling (validated reference palette; rounds use the first 3 slots)
SURFACE = "#fcfcfb"
INK = "#0b0b0b"
INK_2 = "#52514e"
GRID = "#e4e3df"
NEUTRAL = "#8a8984"
ROUND_COLORS = {1: "#2a78d6", 2: "#eb6834", 3: "#1baf7a"}   # blue, orange, aqua
POS_COLOR, NEG_COLOR = "#2a78d6", "#eb6834"

# Thresholds used for flags and the verdict (stated in the report)
NEAR_DUP_Z = 0.01          # every feature changes < 1% of its global std
OUTLIER_ROBUST_Z = 5.0     # |robust z| within the sample's own visit
VISIT_DEVIATION_LIMIT = 0.5  # visit mean vs other rounds, in target-spread units
HIGH_FACE_SPEED = 0.3      # inter-eye distances per second
HIGH_HEAD_SPEED = 5.0      # degrees per second
MIN_SEPARATION_D = 3.0     # min pairwise target distance (pooled-std units)
MIN_ROUND_PROFILE_CORR = 0.9
MAX_FLAGGED_FRACTION = 0.05


def _setup_matplotlib():
    import matplotlib
    matplotlib.use("Agg")                     # file output only, no window
    import matplotlib.pyplot as plt
    plt.rcParams.update({
        "figure.facecolor": SURFACE, "axes.facecolor": SURFACE,
        "savefig.facecolor": SURFACE, "axes.edgecolor": GRID,
        "axes.labelcolor": INK_2, "xtick.color": INK_2, "ytick.color": INK_2,
        "text.color": INK, "axes.titlecolor": INK, "axes.titlesize": 11,
        "axes.labelsize": 9, "xtick.labelsize": 8, "ytick.labelsize": 8,
        "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6,
        "axes.spines.top": False, "axes.spines.right": False,
        "legend.frameon": False, "legend.fontsize": 8, "font.size": 9,
    })
    return plt


# Analysis helpers

def pooled_within_std(df, feats, group="target_id") -> pd.Series:
    """Square root of the average within-group variance (groups have equal n)."""
    return np.sqrt(df.groupby(group)[feats].var(ddof=1).mean())


def pairwise_separation(df, feats, group="target_id") -> pd.DataFrame:
    """
    For each pair of targets: distance between their feature means, with each
    feature measured in units of its pooled within-target standard deviation
    (a diagonal Mahalanobis distance). D = 1 means the means differ by about one
    "noise width"; D >= 3 means the clusters are clearly apart.
    """
    means = df.groupby(group)[feats].mean()
    s = pooled_within_std(df, feats, group).replace(0, np.nan)
    z = means / s
    rows = []
    for a, b in combinations(means.index, 2):
        diff = (z.loc[a] - z.loc[b]).abs()
        rows.append({"target_a": a, "target_b": b,
                     "distance_D": float(np.sqrt((diff ** 2).sum())),
                     "best_single_feature": diff.idxmax(),
                     "best_single_feature_d": float(diff.max())})
    return pd.DataFrame(rows).sort_values("distance_D").reset_index(drop=True)


def feature_quality(df, feats) -> pd.DataFrame:
    """
    Per feature:
      corr_x / corr_y : Pearson correlation with target_x_norm / target_y_norm
      eta2_target     : share of total variance explained by WHICH target was viewed
      fisher_ratio    : variance of the 9 target means / pooled within-target variance
      visit_share     : share of within-target variance that is between visits
                        (high = samples of one visit are similar, so the
                        effective sample size is closer to the number of visits)
    """
    out = []
    total_mean = df[feats].mean()
    for f in feats:
        x = df[f]
        ss_tot = ((x - total_mean[f]) ** 2).sum()
        g = df.groupby("target_id")[f]
        ss_between = (g.count() * (g.mean() - total_mean[f]) ** 2).sum()
        ss_within = ss_tot - ss_between
        v = df.groupby(["target_id", "visit_id"])[f]
        ss_visit = (v.count() * (v.mean() - df["target_id"].map(g.mean())
                                 .groupby([df["target_id"], df["visit_id"]]).first()) ** 2).sum()
        pooled_var = g.var(ddof=1).mean()
        out.append({
            "feature": f,
            "group": next((k for k, v_ in ef.FEATURE_GROUPS.items() if f in v_), "?"),
            "corr_x": x.corr(df["target_x_norm"]),
            "corr_y": x.corr(df["target_y_norm"]),
            "eta2_target": ss_between / ss_tot if ss_tot > 0 else np.nan,
            "fisher_ratio": g.mean().var(ddof=1) / pooled_var if pooled_var > 0 else np.nan,
            "visit_share": ss_visit / ss_within if ss_within > 0 else np.nan,
        })
    return pd.DataFrame(out)


def round_consistency(df, feats) -> pd.DataFrame:
    """
    For each feature: the 9 per-target means computed separately for every
    round form a 'profile'. If the rounds agree, the profiles correlate highly.
    round_offset_ratio = typical spread of a target's round means divided by
    the spread of the target means (small = consistent across rounds).
    """
    out = []
    rounds = sorted(df["round_id"].unique())
    for f in feats:
        prof = df.groupby(["round_id", "target_id"])[f].mean().unstack()
        corrs = [prof.loc[a].corr(prof.loc[b]) for a, b in combinations(rounds, 2)]
        spread_targets = df.groupby("target_id")[f].mean().std(ddof=1)
        spread_rounds = prof.std(ddof=1, axis=0).mean()
        out.append({"feature": f,
                    "min_profile_corr": float(np.nanmin(corrs)) if corrs else np.nan,
                    "mean_profile_corr": float(np.nanmean(corrs)) if corrs else np.nan,
                    "round_offset_ratio": spread_rounds / spread_targets if spread_targets > 0 else np.nan})
    return pd.DataFrame(out)


def flag_samples(df, feats) -> pd.DataFrame:
    """
    SAMPLE-level flags. Each sample is compared with the other samples of its
    OWN VISIT (same target, same round), using robust median/MAD z-scores.
    Comparing within the target (pooling 3 rounds) would wrongly flag whole
    visits whenever the head shifted slightly between rounds. Visit-level
    differences are handled separately by flag_visits().
    The MAD scale has a floor of half the pooled within-visit std, so tiny
    MADs in very stable visits do not produce huge z-scores.
    Also flags samples taken while the head was moving.
    """
    flags = {i: [] for i in df.index}
    worst = pd.Series(0.0, index=df.index)
    worst_feat = pd.Series("", index=df.index)
    pooled_visit_std = np.sqrt(df.groupby("visit_id")[feats].var(ddof=1).mean())
    for _, grp in df.groupby("visit_id"):
        med = grp[feats].median()
        mad = (grp[feats] - med).abs().median() * 1.4826
        scale = np.maximum(mad, 0.5 * pooled_visit_std).replace(0, np.nan)
        z = ((grp[feats] - med) / scale).abs()
        for i in grp.index:
            row = z.loc[i]
            if row.max() > worst[i]:
                worst[i], worst_feat[i] = row.max(), row.idxmax()
            for f in row[row > OUTLIER_ROBUST_Z].index:
                flags[i].append(f"outlier:{f}(z={row[f]:.1f})")
    for i in df.index:
        if df.at[i, "face_speed"] > HIGH_FACE_SPEED:
            flags[i].append(f"face_moving({df.at[i, 'face_speed']:.2f})")
        if df.at[i, "head_speed"] > HIGH_HEAD_SPEED:
            flags[i].append(f"head_turning({df.at[i, 'head_speed']:.1f}deg/s)")
    rows = [{"sample_id": df.at[i, "sample_id"], "target_id": df.at[i, "target_id"],
             "round_id": df.at[i, "round_id"], "visit_id": df.at[i, "visit_id"],
             "t_since_onset_s": df.at[i, "t_since_onset_s"],
             "max_robust_z": round(float(worst[i]), 2), "max_z_feature": worst_feat[i],
             "reasons": "; ".join(flags[i])}
            for i in df.index if flags[i]]
    return pd.DataFrame(rows)


def flag_visits(df, core_feats) -> pd.DataFrame:
    """
    VISIT-level check. For each visit, compare its mean of each core eye
    feature with the mean of the OTHER visits to the same target, and divide
    by the spread of the 9 target means for that feature (std across targets).
    deviation = 0.5 means the visit is shifted by half the typical difference
    between targets, i.e. a large part of the way towards a neighbouring
    target. Visits above VISIT_DEVIATION_LIMIT are SUSPICIOUS (e.g. the user
    was looking slightly off the dot). Nothing is removed.
    Head-position change of the visit is reported for information only.
    """
    tmeans = df.groupby("target_id")[core_feats].mean()
    spread = tmeans.std(ddof=1).replace(0, np.nan)
    vmeans = df.groupby(["target_id", "visit_id"])[core_feats + ["face_scale", "head_yaw",
                                                                  "head_pitch", "round_id"]].mean()
    rows = []
    for (tid, vid), r in vmeans.iterrows():
        others = vmeans.loc[tid].drop(index=vid)
        if others.empty:
            continue
        dev = ((r[core_feats] - others[core_feats].mean()).abs() / spread)
        rows.append({"visit_id": vid, "target_id": tid, "round_id": int(r.round_id),
                     "max_deviation": float(dev.max()), "worst_feature": dev.idxmax(),
                     **{f"dev_{f}": float(dev[f]) for f in core_feats},
                     "face_scale": r.face_scale, "head_yaw": r.head_yaw, "head_pitch": r.head_pitch})
    out = pd.DataFrame(rows).sort_values("max_deviation", ascending=False).reset_index(drop=True)
    out["suspicious"] = out.max_deviation > VISIT_DEVIATION_LIMIT
    return out


def check_coordinates(df, meta) -> list[tuple[str, bool, str]]:
    res = []
    ok_x = np.array_equal(df.target_x_px, (df.target_x_norm * (df.screen_w - 1)).round().astype(int))
    ok_y = np.array_equal(df.target_y_px, (df.target_y_norm * (df.screen_h - 1)).round().astype(int))
    res.append(("pixel = round(fraction x (screen size - 1))", ok_x and ok_y, ""))
    per_t = df.groupby("target_id")[["target_x_px", "target_y_px", "target_x_norm", "target_y_norm"]].nunique()
    res.append(("each target_id has exactly one position", bool((per_t == 1).all().all()), ""))
    pos = df.groupby("target_id")[["target_x_norm", "target_y_norm"]].first()
    cols = {v: i for i, v in enumerate(sorted(pos.target_x_norm.unique()))}
    rows_ = {v: i for i, v in enumerate(sorted(pos.target_y_norm.unique()))}
    expected = {t: 3 * rows_[r.target_y_norm] + cols[r.target_x_norm] + 1 for t, r in pos.iterrows()}
    res.append(("target ids in reading order (1 = top-left, 9 = bottom-right)",
                all(expected[t] == t for t in expected), ""))
    inside = ((df.target_x_px >= 0) & (df.target_x_px < df.screen_w)
              & (df.target_y_px >= 0) & (df.target_y_px < df.screen_h)).all()
    res.append(("all targets inside the screen", bool(inside), ""))
    same_screen = (df.screen_w.nunique() == 1 and df.screen_h.nunique() == 1
                   and df.screen_w.iloc[0] == meta.get("screen_w") and df.screen_h.iloc[0] == meta.get("screen_h"))
    res.append(("screen size constant and equal to metadata", bool(same_screen),
                f"{df.screen_w.iloc[0]}x{df.screen_h.iloc[0]}"))
    wr = meta.get("window_rect")
    win_ok = bool(wr) and wr[2] == meta.get("screen_w") and wr[3] == meta.get("screen_h")
    res.append(("fullscreen window matched the screen (no stretching)", win_ok, str(wr)))
    return res


# Figures

def fig_eye_by_target(plt, df, out):
    feats = ef.FEATURE_GROUPS["eye"]
    fig, axes = plt.subplots(2, 4, figsize=(13, 6), constrained_layout=True)
    for ax, f in zip(axes.ravel(), feats):
        data = [df.loc[df.target_id == t, f] for t in range(1, 10)]
        bp = ax.boxplot(data, positions=range(1, 10), widths=0.55, patch_artist=True,
                        medianprops=dict(color=INK, linewidth=1.5),
                        boxprops=dict(facecolor="#d9d8d3", edgecolor=NEUTRAL, linewidth=0.8),
                        whiskerprops=dict(color=NEUTRAL, linewidth=0.8),
                        capprops=dict(color=NEUTRAL, linewidth=0.8),
                        flierprops=dict(marker="o", markersize=3, markerfacecolor=NEUTRAL,
                                        markeredgecolor="none"))
        for x in (3.5, 6.5):
            ax.axvline(x, color=GRID, linewidth=1.2)
        ax.set_title(f)
        ax.set_xticks(range(1, 10))
        ax.set_xlabel("target id")
        ax.grid(axis="x", visible=False)
    fig.suptitle("Eye-relative features for each of the 9 targets (boxes = middle 50% of 30 "
                 "samples; dividers separate screen rows: 1-3 top, 4-6 middle, 7-9 bottom)",
                 color=INK)
    fig.savefig(out / "01_eye_features_by_target.png", dpi=130)
    plt.close(fig)


def fig_feature_grid(plt, df, out):
    h = (df.r_h_ratio + df.l_h_ratio) / 2
    v = (df.r_v_axis + df.l_v_axis) / 2
    fig, ax = plt.subplots(figsize=(7.5, 6), constrained_layout=True)
    ax.scatter(h, v, s=14, color=NEUTRAL, alpha=0.45, edgecolors="none", label="samples")
    cen = pd.DataFrame({"h": h, "v": v, "t": df.target_id}).groupby("t").mean()
    for line in ([1, 2, 3], [4, 5, 6], [7, 8, 9], [1, 4, 7], [2, 5, 8], [3, 6, 9]):
        ax.plot(cen.loc[line, "h"], cen.loc[line, "v"], color=INK_2, linewidth=1, zorder=2)
    ax.scatter(cen.h, cen.v, s=70, color=INK, zorder=3, edgecolors=SURFACE, linewidths=2,
               label="target mean")
    for t, r in cen.iterrows():
        ax.annotate(str(t), (r.h, r.v), xytext=(7, 7), textcoords="offset points",
                    fontsize=10, color=INK, fontweight="bold")
    ax.invert_xaxis()
    ax.invert_yaxis()
    ax.set_xlabel("mean h_ratio of both eyes  (axis reversed so screen-left is on the left)")
    ax.set_ylabel("mean v_axis of both eyes  (axis reversed so screen-top is at the top)")
    ax.set_title("Feature space vs screen layout: the 9 targets should form a 3x3 grid")
    ax.legend(loc="lower right")
    fig.savefig(out / "02_feature_space_grid.png", dpi=130)
    plt.close(fig)


def fig_correlation(plt, quality, out):
    q = quality.set_index("feature")
    fig, axes = plt.subplots(1, 2, figsize=(11, 8), sharey=True, constrained_layout=True)
    order = list(q.index)[::-1]
    for ax, col, title in ((axes[0], "corr_x", "Correlation with screen X"),
                           (axes[1], "corr_y", "Correlation with screen Y")):
        vals = q.loc[order, col]
        ax.barh(order, vals, height=0.7,
                color=[POS_COLOR if c >= 0 else NEG_COLOR for c in vals])
        ax.axvline(0, color=INK_2, linewidth=0.8)
        ax.set_xlim(-1, 1)
        ax.set_title(title)
        ax.grid(axis="y", visible=False)
    axes[0].set_xlabel("Pearson r (blue = positive, orange = negative)")
    axes[1].set_xlabel("Pearson r (blue = positive, orange = negative)")
    fig.suptitle("Linear correlation of every feature with the target position", color=INK)
    fig.savefig(out / "03_correlation_with_targets.png", dpi=130)
    plt.close(fig)


def fig_round_consistency(plt, df, out):
    feats = ["r_h_ratio", "l_h_ratio", "r_v_axis", "l_v_axis", "r_openness", "l_openness"]
    fig, axes = plt.subplots(2, 3, figsize=(13, 6.5), constrained_layout=True)
    for ax, f in zip(axes.ravel(), feats):
        for r, off in zip(sorted(df.round_id.unique()), (-0.22, 0.0, 0.22)):
            g = df[df.round_id == r].groupby("target_id")[f]
            ax.errorbar(g.mean().index + off, g.mean(), yerr=g.std(), fmt="o", markersize=5,
                        color=ROUND_COLORS.get(r, NEUTRAL), elinewidth=1, capsize=0,
                        label=f"round {r}")
        ax.set_title(f)
        ax.set_xticks(range(1, 10))
        ax.set_xlabel("target id")
        ax.grid(axis="x", visible=False)
    axes[0, 0].legend(loc="best")
    fig.suptitle("Round consistency: per-target mean +/- std, separately for each round", color=INK)
    fig.savefig(out / "04_round_consistency.png", dpi=130)
    plt.close(fig)


def fig_timeline(plt, df, out):
    t = df.timestamp_s
    fig, axes = plt.subplots(4, 1, figsize=(12, 8.5), sharex=True, constrained_layout=True)
    panels = [("mean h_ratio (both eyes)", (df.r_h_ratio + df.l_h_ratio) / 2),
              ("mean v_axis (both eyes)", (df.r_v_axis + df.l_v_axis) / 2),
              ("face_scale (bigger = closer)", df.face_scale)]
    for ax, (title, y) in zip(axes, panels):
        ax.scatter(t, y, s=8, color=INK_2, edgecolors="none")
        ax.set_title(title, loc="left")
    axes[3].scatter(t, df.head_yaw, s=8, color=ROUND_COLORS[1], label="head_yaw", edgecolors="none")
    axes[3].scatter(t, df.head_pitch, s=8, color=ROUND_COLORS[2], label="head_pitch", edgecolors="none")
    axes[3].set_title("head rotation (degrees)", loc="left")
    axes[3].legend(loc="upper right", ncol=2)
    axes[3].set_xlabel("time since session start (s)")
    starts = df.groupby("round_id").timestamp_s.min()
    for ax in axes:
        for r, s in starts.items():
            if r > 1:
                ax.axvline(s - 1.5, color=NEUTRAL, linestyle="--", linewidth=1)
    ends = df.groupby("round_id").timestamp_s.max()
    top = axes[0].secondary_xaxis("top")             # round names above the first panel
    top.set_xticks([(starts[r] + ends[r]) / 2 for r in starts.index],
                   labels=[f"round {r}" for r in starts.index])
    top.tick_params(length=0, labelsize=9, labelcolor=INK_2)
    top.spines["top"].set_visible(False)
    fig.suptitle("Session timeline (each cluster of dots = one target visit)", color=INK)
    fig.savefig(out / "05_session_timeline.png", dpi=130)
    plt.close(fig)


# Main

def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--csv", default="calibration_data_v2.csv")
    ap.add_argument("--meta", default=None, help="defaults to <csv stem>_meta.json")
    ap.add_argument("--baseline", default="calibration_data.csv",
                    help="original dataset, used only for a separability comparison")
    ap.add_argument("--out", default="verification_v2")
    args = ap.parse_args()

    csv_path = Path(args.csv) if Path(args.csv).is_absolute() else PROJECT_DIR / args.csv
    meta_path = Path(args.meta) if args.meta else csv_path.with_name(csv_path.stem + "_meta.json")
    out = Path(args.out) if Path(args.out).is_absolute() else PROJECT_DIR / args.out
    if not csv_path.is_file():
        sys.exit(f"Dataset not found: {csv_path}")
    out.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(csv_path)                       # read-only; never written back
    meta = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.is_file() else {}
    report = []                                      # markdown lines
    checks = []                                      # (name, status, detail) for the verdict

    def say(line=""):
        print(line)
        report.append(line)

    # Use the feature names actually present in the CSV (in the metadata order)
    meta_feats = meta.get("feature_columns", ef.ALL_FEATURE_NAMES)
    feats = [f for f in meta_feats if f in df.columns]
    missing_cols = [f for f in meta_feats if f not in df.columns]
    groups = {g: [f for f in names if f in feats] for g, names in ef.FEATURE_GROUPS.items()}
    eye = groups["eye"]

    say("# Calibration dataset v2 - verification report")
    say(f"\nDataset: `{csv_path.name}`  |  metadata: `{meta_path.name if meta else 'not found'}`  |  "
        f"created {meta.get('created', '?')}")

    # 1. Dimensions and columns
    say("\n## 1. Dimensions and columns")
    say(f"- Rows (samples): **{len(df)}**, columns: **{df.shape[1]}**")
    say(f"- Feature columns found: {len(feats)} of {len(meta_feats)} expected"
        + (f" (MISSING: {missing_cols})" if missing_cols else ""))
    for g, names in groups.items():
        say(f"  - `{g}` ({len(names)}): {', '.join(names)}")
    other = [c for c in df.columns if c not in feats]
    say(f"- Information columns ({len(other)}): {', '.join(other)}")
    non_numeric = [c for c in df.columns if not pd.api.types.is_numeric_dtype(df[c])]
    say(f"- Non-numeric columns: {non_numeric or 'none'}")
    checks.append(("All expected feature columns present", "PASS" if not missing_cols else "FAIL",
                   f"{len(feats)}/{len(meta_feats)}"))

    # 2. Samples per target and per round
    say("\n## 2. Samples per target and per round")
    per_t = df.target_id.value_counts().sort_index()
    per_r = df.round_id.value_counts().sort_index()
    tr = pd.crosstab(df.target_id, df.round_id)
    say("Samples per target: " + ", ".join(f"T{t}={n}" for t, n in per_t.items()))
    say("Samples per round:  " + ", ".join(f"R{r}={n}" for r, n in per_r.items()))
    say(f"Samples per (target, round): min {tr.values.min()}, max {tr.values.max()}; "
        f"visits: {df.visit_id.nunique()}; incomplete visits in metadata: "
        f"{len(meta.get('incomplete_visits', []))}; rejected candidate frames: "
        f"{meta.get('rejected_counts', '?')}")
    balanced = per_t.nunique() == 1 and len(per_t) == 9 and tr.values.min() > 0
    checks.append(("All 9 targets present, balanced, in every round",
                   "PASS" if balanced else "WARN", f"{per_t.min()}-{per_t.max()} per target"))

    # 3. Missing and infinite values
    say("\n## 3. Missing and infinite values")
    n_nan = int(df.isna().sum().sum())
    num = df.select_dtypes(include=[np.number])
    n_inf = int(np.isinf(num.to_numpy()).sum())
    say(f"- Missing (NaN) values in the whole table: **{n_nan}**")
    say(f"- Infinite values: **{n_inf}**")
    if n_nan:
        say("  - Columns with NaN: " + str(df.isna().sum()[df.isna().sum() > 0].to_dict()))
    checks.append(("No missing / infinite values", "PASS" if n_nan == 0 and n_inf == 0 else "FAIL",
                   f"NaN={n_nan}, inf={n_inf}"))

    # 4. Duplicates
    say("\n## 4. Duplicate and near-duplicate samples")
    exact = int(df.duplicated(subset=feats).sum())
    z = (df[feats] - df[feats].mean()) / df[feats].std(ddof=1).replace(0, np.nan)
    z = z.fillna(0)
    near, nn_within, nn_between = 0, [], []
    for _, grp in df.groupby("visit_id"):
        zi = z.loc[grp.sort_values("sample_id").index].to_numpy()
        if len(zi) > 1:
            d = np.abs(np.diff(zi, axis=0)).max(axis=1)
            near += int((d < NEAR_DUP_Z).sum())
    # typical distance between consecutive samples vs between visits of the same target
    zeye = z[eye]
    for _, grp in df.groupby("visit_id"):
        zi = zeye.loc[grp.sort_values("sample_id").index].to_numpy()
        nn_within.extend(np.linalg.norm(np.diff(zi, axis=0), axis=1))
    for _, grp in df.groupby("target_id"):
        m = zeye.loc[grp.index].groupby(grp.visit_id).mean().to_numpy()
        nn_between.extend(np.linalg.norm(a - b) for a, b in combinations(m, 2))
    say(f"- Exact duplicate feature rows: **{exact}** (original dataset: 32 of 270 rows "
        "were identical to the previous row)")
    say(f"- Near-duplicates (consecutive samples where every feature changed by < "
        f"{NEAR_DUP_Z:.0%} of its std): **{near}**")
    say(f"- Median eye-feature distance between consecutive samples of a visit: "
        f"{np.median(nn_within):.3f}; between visit means of the same target: "
        f"{np.median(nn_between):.3f} (global-std units)")
    checks.append(("No exact duplicates", "PASS" if exact == 0 else "WARN", f"{exact} rows"))

    # 5. Overall statistics
    say("\n## 5. Overall statistics of every feature")
    overall = df[feats + ["face_speed", "head_speed", "eye_speed"]].agg(["mean", "std", "min", "max"]).T
    overall.to_csv(out / "table_overall_stats.csv")
    say("```")
    say(overall.to_string(float_format=lambda x: f"{x:10.4f}"))
    say("```")

    # 6 and 7. Grouped statistics
    by_t = df.groupby("target_id")[feats].agg(["mean", "std"])
    by_r = df.groupby("round_id")[feats].agg(["mean", "std"])
    by_t.to_csv(out / "table_stats_by_target.csv")
    by_r.to_csv(out / "table_stats_by_round.csv")
    say("\n## 6. Key features by target (mean, with std in brackets)")
    key = ["r_h_ratio", "l_h_ratio", "r_v_axis", "l_v_axis", "r_v_lid", "l_v_lid",
           "r_openness", "l_openness"]
    key = [k for k in key if k in feats]
    tbl = pd.DataFrame({k: [f"{by_t.loc[t, (k, 'mean')]:.3f} ({by_t.loc[t, (k, 'std')]:.3f})"
                            for t in by_t.index] for k in key}, index=by_t.index)
    say("```")
    say(tbl.to_string())
    say("```")
    say("Full table for all features: `table_stats_by_target.csv`.")

    say("\n## 7. Head position / pose by round (mean)")
    head_cols = groups["head"]
    say("```")
    say(df.groupby("round_id")[head_cols].mean().to_string(float_format=lambda x: f"{x:8.4f}"))
    say("```")
    say("Full table for all features: `table_stats_by_round.csv`.")

    # 8. Correlation
    say("\n## 8. Correlation with target X / Y")
    quality = feature_quality(df, feats)
    quality.to_csv(out / "table_feature_quality.csv", index=False)
    qs = quality.set_index("feature")
    say("Strongest linear relationships (|r| >= 0.7):")
    for axis in ("x", "y"):
        strong = qs[f"corr_{axis}"].abs().sort_values(ascending=False)
        strong = strong[strong >= 0.7]
        say(f"- screen {axis.upper()}: " + (", ".join(f"{f} ({qs.at[f, f'corr_{axis}']:+.2f})"
                                                     for f in strong.index) or "none"))
    say("\nPer-feature table (eta2 = share of variance explained by the target; "
        "Fisher = between-target / within-target variance; visit_share = share of "
        "within-target variance that comes from differences between visits):")
    say("```")
    say(quality.to_string(index=False, float_format=lambda x: f"{x:7.3f}"))
    say("```")

    # 10. Distinguishability (computed before 9 so the report can cite it)
    say("\n## 9-10. Are the 9 targets distinguishable?")
    sep_eye = pairwise_separation(df, eye)
    sep_eye.to_csv(out / "table_target_separation.csv", index=False)
    comparisons = {"v2 eye features (8)": (df, eye),
                   "v2 gaze blendshapes (8)": (df, groups["blend"]),
                   "v2 raw iris pixels (4)": (df, groups["raw_iris"]),
                   "v2 head features (6)": (df, head_cols)}
    base_path = PROJECT_DIR / args.baseline
    if base_path.is_file():
        base = pd.read_csv(base_path)
        bfe = [c for c in ("iris1_x", "iris1_y", "iris2_x", "iris2_y") if c in base.columns]
        if len(bfe) == 4:
            comparisons["ORIGINAL dataset raw iris pixels (4)"] = (base, bfe)
    say("Pairwise separation D between target means, in units of the pooled "
        "within-target std (D >= 3: clearly separated; D < 1: overlapping):")
    say("```")
    say(f"{'feature set':<40}{'min D':>8}{'median D':>10}   least separable pair")
    sep_summary = {}
    for name, (data, cols) in comparisons.items():
        s = pairwise_separation(data, cols)
        sep_summary[name] = s
        r0 = s.iloc[0]
        say(f"{name:<40}{r0.distance_D:8.2f}{s.distance_D.median():10.2f}   "
            f"T{int(r0.target_a)} vs T{int(r0.target_b)}")
    say("```")
    say("Five least separable target pairs using eye features:")
    say("```")
    say(sep_eye.head(5).to_string(index=False, float_format=lambda x: f"{x:.2f}"))
    say("```")
    min_d = sep_eye.distance_D.min()
    checks.append(("Targets distinguishable with eye features (min D >= 3)",
                   "PASS" if min_d >= MIN_SEPARATION_D else "WARN", f"min D = {min_d:.2f}"))

    # horizontal vs vertical signal strength
    hcols = [c for c in ("r_h_ratio", "l_h_ratio") if c in feats]
    vcols = [c for c in ("r_v_axis", "l_v_axis") if c in feats]
    col_means = df.groupby("target_x_norm")[hcols].mean().mean(axis=1)
    row_means = df.groupby("target_y_norm")[vcols].mean().mean(axis=1)
    h_noise = pooled_within_std(df, hcols).mean()
    v_noise = pooled_within_std(df, vcols).mean()
    h_snr = (col_means.max() - col_means.min()) / h_noise
    v_snr = (row_means.max() - row_means.min()) / v_noise
    say(f"\nSignal-to-noise along each screen axis: horizontal (h_ratio) range across columns "
        f"= {col_means.max() - col_means.min():.3f} vs within-target std {h_noise:.4f} "
        f"-> ratio {h_snr:.1f}; vertical (v_axis) range across rows = "
        f"{row_means.max() - row_means.min():.3f} vs std {v_noise:.4f} -> ratio {v_snr:.1f}.")
    row_steps = np.diff(row_means.to_numpy())
    say(f"v_axis step top->middle row: {row_steps[0]:+.4f}, middle->bottom row: {row_steps[1]:+.4f}"
        if len(row_steps) == 2 else "")

    # 11. Outliers
    say("\n## 11. Outliers and suspicious samples (flagged, NOT removed)")
    say("Two levels are checked separately. (A first version of this script compared samples "
        "with all 30 samples of their target; it flagged 93 samples (34%), almost all as complete "
        "visits whose head position had shifted slightly between rounds. That mixed normal "
        "between-round head drift with sample errors, so the check was split as below.)")
    flagged = flag_samples(df, eye + groups["blend"])
    flagged.to_csv(out / "table_flagged_samples.csv", index=False)
    frac = len(flagged) / len(df)
    say(f"\n**(a) Sample level:** |robust z| > {OUTLIER_ROBUST_Z} compared with the other samples "
        f"of the same visit (eye + blendshape features), or face speed > {HIGH_FACE_SPEED} / "
        f"head speed > {HIGH_HEAD_SPEED} deg/s when the sample was taken.")
    say(f"- Flagged samples: **{len(flagged)}** of {len(df)} ({frac:.1%})")
    if len(flagged):
        say("```")
        say(flagged.to_string(index=False, max_colwidth=80))
        say("```")
    checks.append((f"Sample-level flags < {MAX_FLAGGED_FRACTION:.0%}",
                   "PASS" if frac < MAX_FLAGGED_FRACTION else "WARN", f"{frac:.1%}"))

    core = [c for c in ("r_h_ratio", "l_h_ratio", "r_v_axis", "l_v_axis") if c in feats]
    visits = flag_visits(df, core)
    visits.to_csv(out / "table_visit_deviation.csv", index=False)
    n_susp = int(visits.suspicious.sum())
    say(f"\n**(b) Visit level:** a visit is SUSPICIOUS if its mean of a core eye feature "
        f"({', '.join(core)}) differs from the other rounds of the same target by more than "
        f"{VISIT_DEVIATION_LIMIT} x the spread between target means.")
    say(f"- Suspicious visits: **{n_susp}** of {len(visits)}. Eight largest deviations "
        "(full table: `table_visit_deviation.csv`):")
    say("```")
    say(visits.head(8)[["visit_id", "target_id", "round_id", "max_deviation", "worst_feature",
                        "suspicious", "face_scale", "head_yaw", "head_pitch"]]
        .to_string(index=False, float_format=lambda x: f"{x:.3f}"))
    say("```")
    checks.append(("No suspicious visits", "PASS" if n_susp == 0 else "WARN",
                   f"{n_susp} of {len(visits)}"))

    # 12. Coordinates
    say("\n## 12. Target coordinate checks")
    coord = check_coordinates(df, meta)
    for name, ok, detail in coord:
        say(f"- [{'PASS' if ok else 'FAIL'}] {name}" + (f" ({detail})" if detail else ""))
    say("\nTarget positions:")
    say("```")
    say(df.groupby("target_id")[["target_x_px", "target_y_px", "target_x_norm", "target_y_norm"]]
        .first().to_string())
    say("```")
    checks.append(("Target coordinates consistent", "PASS" if all(o for _, o, _ in coord) else "FAIL", ""))

    # 13. Round consistency
    say("\n## 13. Consistency of the three rounds")
    rc = round_consistency(df, eye + head_cols)
    say("min_profile_corr = lowest correlation between two rounds' 9-target mean "
        "profiles (1.0 = identical pattern); round_offset_ratio = spread between rounds / "
        "spread between targets (small = consistent):")
    say("```")
    say(rc.to_string(index=False, float_format=lambda x: f"{x:7.3f}"))
    say("```")
    core = rc.set_index("feature").loc[[c for c in hcols + vcols]]
    core_min = core.min_profile_corr.min()
    checks.append(("Rounds agree on the main eye features (profile r >= 0.9)",
                   "PASS" if core_min >= MIN_ROUND_PROFILE_CORR else "WARN",
                   f"lowest r = {core_min:.3f}"))

    # Figures (item 9)
    plt = _setup_matplotlib()
    fig_eye_by_target(plt, df, out)
    fig_feature_grid(plt, df, out)
    fig_correlation(plt, quality, out)
    fig_round_consistency(plt, df, out)
    fig_timeline(plt, df, out)
    say("\n## Figures")
    for f in sorted(out.glob("*.png")):
        say(f"- `{f.name}`")

    # 14. Verdict and limitations
    say("\n## 14. Verdict")
    say("| Check | Result | Detail |")
    say("|---|---|---|")
    for name, status, detail in checks:
        say(f"| {name} | {status} | {detail} |")
    n_fail = sum(s == "FAIL" for _, s, _ in checks)
    n_warn = sum(s == "WARN" for _, s, _ in checks)
    if n_fail:
        verdict = "NOT SUITABLE for training until the FAILED checks are fixed."
    elif n_warn:
        verdict = "USABLE FOR TRAINING WITH CAUTION (see warnings)."
    else:
        verdict = "The dataset APPEARS SUITABLE for training a per-user gaze model."
    say(f"\n**Verdict: {verdict}** This is a data-quality judgement only; it does NOT "
        "measure gaze accuracy, which can only be measured in Phase 5.")

    n_visits = df.visit_id.nunique()
    vis_share = qs.loc[eye, "visit_share"].median()
    say("\n**Limitations that remain:**")
    say(f"1. Only {df.target_id.nunique()} screen positions (3 distinct X values and 3 distinct Y "
        "values). Predicting positions BETWEEN them is untested by this data; the leave-one-"
        "target-out test in Phase 5 is the only check of that, and it requires extrapolation "
        "for edge targets.")
    say(f"2. Samples within one visit are correlated (median visit_share of eye features = "
        f"{vis_share:.2f}). The effective number of independent observations is closer to "
        f"{n_visits} visits than to {len(df)} samples, so random sample-level train/test splits "
        "would be over-optimistic. Phase 5 should split by target, visit or round.")
    say(f"3. Vertical gaze signal is weaker than horizontal (signal-to-noise {v_snr:.1f} vs "
        f"{h_snr:.1f}); expect larger Y errors relative to the target spacing.")
    say(f"4. One user, one session, one seating position and lighting. Head movement was small "
        f"(face_scale {df.face_scale.min():.3f}-{df.face_scale.max():.3f}, yaw "
        f"{df.head_yaw.min():.1f} to {df.head_yaw.max():.1f} deg), so a model trained here is not "
        "shown to tolerate large head movements or a different session.")
    say("5. Head-pose features vary mostly with noise and slow drift here, not with the target, "
        "so their usefulness cannot be judged from this dataset alone.")

    (out / "report.md").write_text("\n".join(report), encoding="utf-8")
    print(f"\nReport and figures saved to: {out}")


if __name__ == "__main__":
    main()
