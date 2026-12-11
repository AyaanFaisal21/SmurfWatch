"""Results and figures of the report.

Each function returns a table or a figure for one part of the report. run.py calls them
in the order of the report and prints or saves what they return.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy import stats
from sklearn.metrics import roc_auc_score

from . import eda, model as M, tiers

FIG_DIR = Path("figures")
SCORING = "Gradient boosting"            # the model that scores accounts
READING = "Ridge, one slope per role"    # the model that is read
GAPS = (1, 2, 3, 4, 5)


def save(fig, name, fig_dir=FIG_DIR):
    """Write a figure as a PNG file for the report."""
    fig_dir = Path(fig_dir)
    fig_dir.mkdir(parents=True, exist_ok=True)
    fig.savefig(fig_dir / f"{name}.png", dpi=200, bbox_inches="tight", facecolor=eda.SURFACE)
    return fig


def prepare(proc="data/processed"):
    """The model table with a fold number per row."""
    df = M.model_frame(proc=proc)
    df["fold"] = M.make_folds(df)
    return df


# ---- the skill model --------------------------------------------------------------
def run_ladder(df, labels=None):
    """Out-of-fold predictions and fold scores for each rung of the model ladder."""
    preds, tables = {}, {}
    for label in labels or M.LADDER:
        kind, grid, feats = M.LADDER[label]
        preds[label], tables[label] = M.run_model(kind, df, grid=grid, features=feats)
    return preds, tables


def fig_ladder(table):
    fig, ax = plt.subplots(figsize=(8, 3.5))
    M.dot_interval(ax, table.index, table["MAE"], table["MAE"] - table["MAE spread"], table["MAE"] + table["MAE spread"],
                   xlabel="Error on one game, in levels (MAE on held-out folds)\nwhiskers: spread over the five folds",
                   title="Error of each model on the level of the lobby")
    fig.tight_layout()
    return fig


def leakage_checks(df):
    """Two measured leakage checks: what predicts the label, and how the split changes the score."""
    _, own = M.run_model("boosting", df)
    others = pd.concat([M.others_mean(df, ["cs_pm", "vision_pm", "gold_10", "kp", "deaths_pm"]).add_prefix("others_"),
                        df[["role", "level", "anchor", "fold", "match_id", "player"]]], axis=1)
    _, oth = M.run_model("boosting", others, features=[c for c in others.columns if c.startswith("others_")])
    pace = df.assign(kills_pm_match=df.groupby("match_id")["deaths_pm"].transform("sum"))
    _, pc = M.run_model("boosting", pace, features=["minutes", "kills_pm_match"])
    trap = pd.DataFrame({"R2": [t["R2"].mean() for t in (own, oth, pc)], "MAE": [t["MAE"].mean() for t in (own, oth, pc)]},
                        index=["The player's own statistics (18 columns)", "Averages of the other nine players (5 columns)",
                               "Pace of the game: length and kills per minute (2 columns)"])
    return trap, M.split_ablation(df, "boosting")


def shared_account_check(df, kinds=("ridge", "boosting", "network")):
    """Rule L3 has a known gap: in Master+ one account can play under several sampled players.

    Each model is scored twice: with the normal folds, and with every training row of an
    account that also plays in the held-out fold removed. Removal also takes away Master+
    training rows, which hurts all Master+ predictions. The memory effect is the extra loss
    on shared accounts beyond the loss on accounts that are in one fold only.
    """
    y, seen, top, rows = df["level"].to_numpy(), M.seen_elsewhere(df), df["level"].to_numpy() == 7, []
    for kind in kinds:
        p0, _ = M.run_model(kind, df)
        p1, _ = M.run_model(kind, df, strict_accounts=True)
        e0, e1 = np.abs(p0 - y), np.abs(p1 - y)
        shared, single = e1[seen & top].mean() - e0[seen & top].mean(), e1[~seen & top].mean() - e0[~seen & top].mean()
        rows.append({"model": kind, "shared accounts: normal": e0[seen & top].mean(), "shared accounts: strict": e1[seen & top].mean(),
                     "one-fold accounts: normal": e0[~seen & top].mean(), "one-fold accounts: strict": e1[~seen & top].mean(),
                     "extra loss on shared accounts": shared - single})
    return pd.DataFrame(rows).set_index("model")


def fig_bias_variance(df, boosting_settings):
    """Training and validation error against model flexibility, and validation error against data volume."""
    tree = M.complexity_curve("tree", "max_depth", [1, 2, 3, 4, 6, 8, 10, 14, None], df)
    boost = M.staged_curve(df, max_iter=400, step=20, **boosting_settings)
    learn = M.learning_curve(["ridge", "boosting"], df, settings={"ridge": {"alpha": 0.1}, "boosting": boosting_settings})
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.8))
    for ax, curve, xs in ((axes[0], tree, np.arange(len(tree))), (axes[1], boost, boost.index.to_numpy())):
        for name, color in (("training", eda.SERIES[1]), ("validation", eda.SERIES[0])):
            mean, sd = curve[(name, "mean")].to_numpy(), curve[(name, "std")].to_numpy()
            ax.plot(xs, mean, color=color, marker="o", markersize=3.5, label=f"{name} folds")
            ax.fill_between(xs, mean - sd, mean + sd, color=color, alpha=0.18, linewidth=0)
        ax.set_ylim(0, 2.2)
    axes[0].set_xticks(np.arange(len(tree))); axes[0].set_xticklabels(tree.index)
    axes[0].set_xlabel("Maximum depth of one decision tree"); axes[0].set_ylabel("Error in levels (MAE)")
    axes[1].set_xlabel("Number of trees in gradient boosting")
    axes[0].legend(loc="lower left")
    M.titles(axes[0], "Decision tree, by depth", "bands: spread over the five folds")
    M.titles(axes[1], "Gradient boosting, by number of trees", f"depth {boosting_settings.get('max_depth')}, learning rate {boosting_settings.get('learning_rate')}")
    names = {"ridge": ("Ridge", eda.INK2, "--"), "boosting": ("Gradient boosting", eda.INK, "-")}
    for kind, (label, color, style) in names.items():
        d = learn[learn["model"] == kind]
        axes[2].plot(d["players"], d["MAE"], color=color, linestyle=style, marker="o", markersize=3.5)
        axes[2].annotate(label, (d["players"].iloc[-1], d["MAE"].iloc[-1]), xytext=(-4, 9 if kind == "ridge" else -13),
                         textcoords="offset points", ha="right", fontsize=9, color=color)
    axes[2].set_ylim(1.45, 1.70)
    axes[2].set_xlabel("Sampled players in the training folds"); axes[2].set_ylabel("Validation error in levels (MAE)")
    M.titles(axes[2], "Validation error, by amount of data", "the vertical axis does not start at zero")
    fig.tight_layout()
    return fig, tree, boost, learn


def fig_predicted_vs_true(df, pred, label):
    y, levels = df["level"].to_numpy(), range(len(M.LEVELS))
    fig, ax = plt.subplots(figsize=(8, 3.9))
    bp = ax.boxplot([pred[y == k] for k in levels], positions=list(levels), widths=0.55, showfliers=False, patch_artist=True,
                    medianprops={"color": eda.INK, "linewidth": 1.4}, whiskerprops={"color": eda.AXIS, "linewidth": 1},
                    capprops={"color": eda.AXIS, "linewidth": 1}, boxprops={"linewidth": 0})
    for patch, color in zip(bp["boxes"], M.LEVEL_COLORS):
        patch.set_facecolor(color)
    ax.plot(list(levels), list(levels), color=eda.INK, linewidth=1, linestyle="--")
    ax.annotate("a perfect prediction", (6.4, 6.4), xytext=(-6, 8), textcoords="offset points", ha="right", fontsize=8, color=eda.INK2)
    ax.set_xticks(list(levels)); ax.set_xticklabels(M.LEVELS)
    ax.set_yticks(list(levels)); ax.set_yticklabels(M.LEVELS)
    ax.set_xlabel("True level of the lobby"); ax.set_ylabel("Predicted level from one game")
    M.titles(ax, f"Predicted level against the true level ({label.lower()})", "held-out predictions; boxes: quartiles and median, whiskers: 1.5 times the box")
    fig.tight_layout()
    return fig


def feature_groups(df):
    """How much each group of features predicts alone (ridge, one slope per role)."""
    sets = {**M.GROUPS, "farming and vision together": M.GROUPS["farming and early economy"] + M.GROUPS["vision"],
            "all 18 features": list(M.FEATURES)}
    rows = []
    for label, cols in sets.items():
        _, t = M.run_model("ridge", df, features=cols, settings={"alpha": 0.1})
        rows.append({"features": label, "columns": len(cols), "R2": t["R2"].mean(), "R2 spread": t["R2"].std(), "MAE": t["MAE"].mean()})
    return pd.DataFrame(rows).set_index("features")


def coefficient_tables(df):
    """Each statistic alone (rank correlation with the level inside a role) and together (ridge coefficient)."""
    feats, y = list(M.FEATURES), df["level"].to_numpy()
    alone = pd.DataFrame({eda.ROLE_SHORT[r]: [stats.spearmanr(df.loc[df["role"] == r, f], y[(df["role"] == r).to_numpy()],
                                                               nan_policy="omit").statistic for f in feats] for r in M.ROLES},
                         index=[M.FEATURES[f] for f in feats])
    model = M.make_model("ridge", alpha=0.1).fit(df[feats + ["role"]], y)
    together = pd.DataFrame(model["model"].coef_[len(M.ROLES):].reshape(len(M.ROLES), len(feats)).T, index=alone.index, columns=alone.columns)
    return alone, together


def fig_coefficients(alone, together):
    fig, axes = plt.subplots(1, 2, figsize=(12, 6.6), sharey=True)
    for ax, table, title, sub in ((axes[0], alone, "Alone: rank correlation with the level", "each statistic by itself, inside one role"),
                                  (axes[1], together, "Together: ridge coefficient", "levels per standard deviation, the other statistics held fixed")):
        limit = float(np.abs(table.to_numpy()).max())
        ax.imshow(table.to_numpy(), cmap=eda.DIVERGING, vmin=-limit, vmax=limit, aspect="auto")
        ax.set_xticks(range(table.shape[1])); ax.set_xticklabels(table.columns)
        ax.set_yticks(range(table.shape[0])); ax.set_yticklabels(table.index, fontsize=9)
        ax.grid(False)
        for i in range(table.shape[0]):
            for j in range(table.shape[1]):
                v = table.iat[i, j]
                ax.text(j, i, f"{v:+.2f}", ha="center", va="center", fontsize=8, color="#ffffff" if abs(v) > 0.6 * limit else eda.INK)
        for edge in (5.5, 8.5):
            ax.axhline(edge, color=eda.SURFACE, linewidth=3)
        M.titles(ax, title, sub)
    fig.tight_layout()
    return fig


# ---- detection ----------------------------------------------------------------------
def run_detection(df, preds, labels, n_boot=200):
    """The whole detection chain for each set of skill predictions."""
    dets = {label: M.detector(df, preds[label], gaps=GAPS) for label in labels}
    grids = {label: M.detection_grid(d["own"], d["planted"], n_boot=n_boot) for label, d in dets.items()}
    return dets, grids


def compare_detectors(grids, games=10, gaps=(2, 3, 4)):
    rows = []
    for label, g in grids.items():
        g = g[g["games"] == games].set_index("gap")
        row = {"skill model": label}
        for k in gaps:
            row[f"AUC, gap {k}"] = g.loc[k, "AUC"]
        for k in gaps:
            row[f"recall at 5%, gap {k}"] = g.loc[k, "recall at 5%"]
        for k in gaps:
            row[f"recall at 1%, gap {k}"] = g.loc[k, "recall at 1%"]
        row["realized FPR at 5%"], row["realized FPR at 1%"] = g["realized FPR at 5%"].iloc[0], g["realized FPR at 1%"].iloc[0]
        rows.append(row)
    return pd.DataFrame(rows).set_index("skill model")


def paired_recall_difference(dets, a, b, games=10, gaps=(2, 3, 4), fprs=(0.05, 0.01), n_boot=400, seed=M.SEED):
    """Recall of model a minus recall of model b at the same false positive rate, with a paired
    bootstrap over accounts. The threshold is set again inside every bootstrap sample."""
    rng, mats = np.random.default_rng(seed), {}
    for label in (a, b):
        w, _ = M.scored_windows(dets[label]["own"], dets[label]["planted"], games)
        mats[label] = {k: M._per_account(v, "score") for k, v in w.items()}
    nat_players = mats[a]["native"][0]
    boots = [rng.integers(0, len(nat_players), len(nat_players)) for _ in range(n_boot)]
    rows = []
    for gap in gaps:
        where = pd.Series(np.arange(len(mats[a][gap][0])), index=mats[a][gap][0]).reindex(nat_players).to_numpy()
        for f in fprs:
            diff, point = [], {}
            for label in (a, b):
                point[label] = (mats[label][gap][1] > np.quantile(mats[label]["native"][1], 1 - f)).mean()
            for bt in boots:
                pos = where[bt]; pos = pos[~np.isnan(pos)].astype(int)
                r = {label: (mats[label][gap][1][pos] > np.quantile(mats[label]["native"][1][bt], 1 - f)).mean() for label in (a, b)}
                diff.append(r[a] - r[b])
            rows.append({"gap": gap, "false positive rate": f"{f:.0%}", a: point[a], b: point[b], "difference": point[a] - point[b],
                         "lo": np.quantile(diff, 0.025), "hi": np.quantile(diff, 0.975)})
    return pd.DataFrame(rows)


def fig_detection(grid):
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.6))
    panels = (("AUC", "AUC: planted against honest accounts", 0.5, 1.0),
              ("recall at 5%", "Recall at a 5% false positive rate", 0.0, 1.0),
              ("recall at 1%", "Recall at a 1% false positive rate", 0.0, 1.0))
    for ax, (col, title, lo, hi) in zip(axes, panels):
        table = grid.pivot(index="gap", columns="games", values=col)
        table.index = [f"{g} level{'s' if g > 1 else ''}" for g in table.index]
        M.grid_heatmap(ax, table, vmin=lo, vmax=hi, xlabel="Games in the window", ylabel="Gap between the account and the lobby" if ax is axes[0] else "")
        M.titles(ax, title)
    fig.tight_layout()
    return fig


def fig_precision(grid, games=10, gaps=(2, 3, 4)):
    g = grid[grid["games"] == games].set_index("gap")
    rates = np.geomspace(0.005, 0.20, 60)
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.8), sharey=True)
    for ax, tag, name in ((axes[0], "5%", "Review flag (threshold at a 5% false positive rate)"),
                          (axes[1], "1%", "Strict flag (threshold at a 1% false positive rate)")):
        fpr = g[f"realized FPR at {tag}"].iloc[0]
        for k in gaps:
            prec = M.precision_at(g.loc[k, f"recall at {tag}"], fpr, rates)
            ax.plot(rates, prec, color=M.GAP_COLORS[k])
            ax.annotate(f"gap {k}", (rates[-1], prec[-1]), xytext=(5, {2: -2, 3: -5, 4: 5}.get(k, 0)), textcoords="offset points",
                        va="center", fontsize=9, color=eda.INK)
        ax.set_xscale("log")
        ax.set_xticks([0.005, 0.01, 0.02, 0.05, 0.10, 0.20]); ax.set_xticklabels(["0.5%", "1%", "2%", "5%", "10%", "20%"])
        ax.set_xlim(0.005, 0.27); ax.set_ylim(0, 1)
        ax.set_xlabel("Share of all accounts that are smurfs (base rate)")
        M.titles(ax, name, f"{games}-game windows; realized false positive rate {fpr:.1%}")
    axes[0].set_ylabel("Precision: share of flags that are right")
    fig.tight_layout()
    return fig


def noise_summary(det, n_values=(1, 3, 5, 10)):
    """The two parts of the honest spread, and the spread of a window mean: measured and from the two-number model."""
    rows = [{"games": n, "measured spread": M.window_means(det["own"], n)["score"].std(),
             "two-number model": float(np.sqrt(det["sd_persistent"] ** 2 + det["sd_game"] ** 2 / n))} for n in n_values]
    return pd.DataFrame(rows).set_index("games")


def calibration_check(df, pred):
    """Mean honest score by lobby level for the naive and the final fit of the native expectation."""
    y, rows = df["level"].to_numpy(), {}
    for label, per_game in (("line fitted on single games", True), ("line fitted on level averages", False)):
        score, _, _ = M.native_scores(df, pred, per_game=per_game)
        rows[label] = pd.Series(score).groupby(y).mean().to_numpy()
    return pd.DataFrame(rows, index=M.LEVELS).T


def dominance_analysis(df, det):
    """Rule D on honest accounts, and protocol B: dominant planted games against dominant native games."""
    d = df.assign(dominant=M.dominant_games(df), score=det["score"])
    own = d[d["own_game"]]
    acc = own.groupby("player").agg(games=("dominant", "size"), dom=("dominant", "sum"), score=("score", "mean"))
    acc = acc[acc["games"] >= 10]
    p0 = acc["dom"].sum() / acc["games"].sum()
    chi2 = float((((acc["dom"] - acc["games"] * p0) ** 2) / (acc["games"] * p0 * (1 - p0))).sum())
    counts = pd.DataFrame([{"dominant games": f"{c} or more", "accounts observed": int((acc["dom"] >= c).sum()),
                            "expected by chance": float(sum(stats.binom.sf(c - 1, n, p0) for n in acc["games"]))} for c in (3, 4, 5, 6)])
    y, rows = df["level"].to_numpy(), []
    nat_all, nat_dom = own["score"].to_numpy(), own.loc[own["dominant"], "score"].to_numpy()
    for gap in GAPS:
        pg = det["planted"][gap]
        src = np.flatnonzero(df["own_game"].to_numpy() & (y >= gap))
        dom = d["dominant"].to_numpy()[src]
        rows.append({"gap": gap,
                     "A: all games": roc_auc_score(np.r_[np.zeros(len(nat_all)), np.ones(len(pg))], np.r_[nat_all, pg["score"]]),
                     "B: dominant against dominant": roc_auc_score(np.r_[np.zeros(len(nat_dom)), np.ones(int(dom.sum()))],
                                                                    np.r_[nat_dom, pg["score"].to_numpy()[dom]]),
                     "planted dominant games": int(dom.sum()), "native dominant games": len(nat_dom)})
    facts = {"share of games that are dominant": float(d["dominant"].mean()), "accounts": int(len(acc)),
             "dominant rate in own games": float(p0), "dispersion chi2": chi2, "dispersion df": int(len(acc) - 1),
             "dispersion p": float(stats.chi2.sf(chi2, len(acc) - 1)),
             "spearman of dominant share and score": float(stats.spearmanr(acc["dom"] / acc["games"], acc["score"]).statistic),
             "mean score of dominant games": float(d.loc[d["dominant"], "score"].mean()),
             "mean score of other games": float(d.loc[~d["dominant"], "score"].mean())}
    return facts, counts, pd.DataFrame(rows).set_index("gap"), d


def account_tables(d, det, games=10):
    """Per-account view for the fairness and error tables. `d` is the frame with score and dominant columns."""
    own = d[d["own_game"]]
    windows, thr = M.scored_windows(det["own"], det["planted"], games)
    info = own.groupby("player").agg(level=("level", "first"), role=("role", lambda s: s.mode().iloc[0]), games=("score", "size"),
                                     score=("score", "mean"), champions=("champion", "nunique"), summoner_level=("summoner_level", "max"),
                                     win_rate=("win", "mean"), dominant_games=("dominant", "sum"))
    nat = windows["native"].groupby("player").agg(**{"flag rate 5%": ("flag 5%", "mean"), "flag rate 1%": ("flag 1%", "mean")}).join(info)
    by_level = nat.groupby("level").agg(accounts=("score", "size"), **{"mean flag rate at 5%": ("flag rate 5%", "mean"),
                                                                       "accounts flagged in most windows": ("flag rate 5%", lambda s: int((s > 0.5).sum()))})
    by_level.index = [M.LEVELS[i] for i in by_level.index]
    by_role = nat.groupby("role", observed=True).agg(accounts=("score", "size"), **{"mean flag rate at 5%": ("flag rate 5%", "mean"),
                                                                                     "accounts flagged in most windows": ("flag rate 5%", lambda s: int((s > 0.5).sum()))})
    by_role.index = [eda.ROLE_SHORT[r] for r in by_role.index]
    recall_rows = {}
    for gap in (2, 3, 4):
        pw = windows[gap].groupby("player").agg(hit=("flag 5%", "mean"), planted_score=("score", "mean")).join(info)
        recall_rows[gap] = pw
    recall_role = pd.DataFrame({f"gap {g}": pw.groupby("role", observed=True)["hit"].mean() for g, pw in recall_rows.items()})
    recall_role.index = [eda.ROLE_SHORT[r] for r in recall_role.index]
    recall_target = pd.DataFrame({f"gap {g}": pw.assign(target=pw["level"] - g).groupby("target")["hit"].mean() for g, pw in recall_rows.items()})
    recall_target.index = [M.LEVELS[int(i)] for i in recall_target.index]
    top = nat[nat["games"] >= 10].sort_values("score", ascending=False).head(8).copy()
    top["level"] = top["level"].map(dict(enumerate(M.LEVELS))); top["role"] = top["role"].map(eda.ROLE_SHORT)
    top.index = [f"account {i + 1}" for i in range(len(top))]
    pw3 = recall_rows[3]
    missed, caught = pw3[pw3["hit"] < 0.5], pw3[pw3["hit"] >= 0.5]
    full = nat[nat["games"] >= 10]
    facts = {"honest accounts flagged in most windows at 5%": int((nat["flag rate 5%"] > 0.5).sum()),
             "honest accounts flagged in most windows at 1%": int((nat["flag rate 1%"] > 0.5).sum()), "honest accounts": int(len(nat)),
             "gap 3 planted accounts": int(len(pw3)), "gap 3 missed in most windows": int(len(missed)),
             "native score of missed accounts": float(missed["score"].mean()), "native score of caught accounts": float(caught["score"].mean()),
             "spearman native and planted score": float(stats.spearmanr(pw3["score"], pw3["planted_score"]).statistic),
             "spearman score and win rate": float(stats.spearmanr(full["score"], full["win_rate"]).statistic),
             "p score and win rate": float(stats.spearmanr(full["score"], full["win_rate"]).pvalue),
             "spearman score and summoner level": float(stats.spearmanr(full["score"], full["summoner_level"]).statistic)}
    cols = ["level", "role", "games", "score", "champions", "summoner_level", "win_rate", "dominant_games", "flag rate 5%", "flag rate 1%"]
    return {"false alarms by level": by_level, "false alarms by role": by_role, "recall by role": recall_role,
            "recall by lobby level": recall_target, "top honest accounts": top[cols], "facts": facts, "thresholds": thr}


def account_age_view(d, n_boot=500, seed=1):
    """Do new accounts (summoner level below 50) score higher than established accounts in the same lobbies?"""
    d = d.assign(new=d["summoner_level"] < eda.LEVEL_CUTOFF,
                 group=pd.cut(d["level"], [-1, 2, 5, 7], labels=["Iron to Silver", "Gold to Emerald", "Diamond and Master+"]))
    cut = {k: np.quantile(d.loc[d["fold"] != k, "score"], 0.95) for k in sorted(d["fold"].unique())}
    d["high"] = d["score"] > d["fold"].map(cut)
    rng, rows = np.random.default_rng(seed), []
    for grp, sub in d.groupby("group", observed=True):
        acc = sub.groupby("player").agg(new=("new", "first"), s=("score", "sum"), n=("score", "size"), h=("high", "sum"))
        A, B = acc[acc["new"]], acc[~acc["new"]]
        diffs, ratios = [], []
        for _ in range(n_boot):
            a, b = A.iloc[rng.integers(0, len(A), len(A))], B.iloc[rng.integers(0, len(B), len(B))]
            diffs.append(a["s"].sum() / a["n"].sum() - b["s"].sum() / b["n"].sum())
            ratios.append((a["h"].sum() / a["n"].sum()) / (b["h"].sum() / b["n"].sum()))
        new, est = sub[sub["new"]], sub[~sub["new"]]
        rows.append({"lobbies": grp, "new accounts": len(A), "rows of new accounts": len(new), "mean score, new": new["score"].mean(),
                     "mean score, established": est["score"].mean(), "difference": new["score"].mean() - est["score"].mean(),
                     "diff lo": np.quantile(diffs, 0.025), "diff hi": np.quantile(diffs, 0.975),
                     "high-score rate, new": new["high"].mean(), "high-score rate, established": est["high"].mean(),
                     "rate ratio": new["high"].mean() / est["high"].mean(), "ratio lo": np.quantile(ratios, 0.025), "ratio hi": np.quantile(ratios, 0.975)})
    return pd.DataFrame(rows).set_index("lobbies")


def real_account_check(d, proc="data/processed", recent_days=60, min_known=3, n_boot=400, seed=3):
    """Does the score follow an account's real rank relative to its lobby?

    Uses the current ranks in ranks.csv (a partial set of lookups) and the ranks of the sampled
    players. The rank of a lobby is estimated in two ways:
      "sampled player"  the rank of the sampled player who brought the match in;
      "lobby median"    the median rank of the other players of the match whose rank is known,
                        when there are `min_known` or more of them.
    An account is out of place when its rank is 2 tiers or more above the lobby.
    Returns (summary table, score by distance for each estimate, rows), or None when ranks.csv is missing.
    """
    path = Path(proc) / "ranks.csv"
    if not path.exists():
        return None

    def rank_numbers(t):
        return pd.Series([tiers.rank_to_number(a, b, c) for a, b, c in zip(t["tier"], t["division"], t["lp"])], index=t["player"].to_numpy())

    ranks = pd.read_csv(path)
    ranks = ranks[ranks["ranked_solo_found"].astype(str) == "True"].drop_duplicates("player")
    sampled = rank_numbers(pd.read_csv(Path(proc) / "players.csv"))
    known = pd.concat([rank_numbers(ranks), sampled])
    known = known[~known.index.duplicated()]
    x = d[d["days_before_latest"] <= recent_days].copy()
    x["rank_no"] = x["player"].map(known)
    x = x.dropna(subset=["rank_no"])
    grp = x.groupby("match_id")["rank_no"]
    x["known"] = grp.transform("size")
    x["others_median"] = grp.transform(lambda g: pd.Series([np.median(np.delete(g.to_numpy(), i)) if len(g) > 1 else np.nan
                                                             for i in range(len(g))], index=g.index))
    x = x[~x["own_game"]].copy()
    x["sampled player"] = (x["rank_no"] - x["anchor"].map(sampled)) / 4          # 4 divisions = 1 tier
    x["lobby median"] = ((x["rank_no"] - x["others_median"]) / 4).where(x["known"] > min_known)
    rng, rows, tables = np.random.default_rng(seed), [], {}
    labels = ["2 or more below", "1 to 2 below", "within 1 tier", "1 to 2 above", "2 or more above"]
    for label in ("sampled player", "lobby median"):
        a = x.dropna(subset=[label]).groupby("player").agg(score=("score", "mean"), above=(label, "mean"), games=("score", "size"))
        a["out_of_place"] = a["above"] >= 2
        boots = [a.iloc[rng.integers(0, len(a), len(a))] for _ in range(n_boot)]
        aucs = [roc_auc_score(b["out_of_place"], b["score"]) for b in boots if b["out_of_place"].nunique() == 2]
        rhos = [stats.spearmanr(b["score"], b["above"]).statistic for b in boots]
        rows.append({"lobby rank taken from": label, "accounts": len(a), "out of place": int(a["out_of_place"].sum()),
                     "AUC": roc_auc_score(a["out_of_place"], a["score"]), "AUC lo": np.quantile(aucs, 0.025), "AUC hi": np.quantile(aucs, 0.975),
                     "Spearman": stats.spearmanr(a["score"], a["above"]).statistic, "Spearman lo": np.quantile(rhos, 0.025), "Spearman hi": np.quantile(rhos, 0.975),
                     "mean score, out of place": a.loc[a["out_of_place"], "score"].mean(),
                     "mean score, within 1 tier": a.loc[a["above"].abs() < 1, "score"].mean(),
                     "share of accounts with 1 or 2 games": (a["games"] <= 2).mean()})
        bins = pd.cut(a["above"], [-np.inf, -2, -1, 1, 2, np.inf], labels=labels)
        tables[label] = a.groupby(bins, observed=True).agg(accounts=("score", "size"), mean_score=("score", "mean"), sem=("score", "sem"))
    return pd.DataFrame(rows).set_index("lobby rank taken from"), tables, x


def old_games_check(d, pred, days=60):
    """Are old games scored like recent ones? Only Iron to Diamond lobbies have old games."""
    y, score = d["level"].to_numpy(), d["score"].to_numpy()
    low, old, err = y < 7, (d["days_before_latest"] > days).to_numpy(), np.abs(pred - y)
    rows = [{"games (Iron to Diamond lobbies)": name, "rows": int((low & m).sum()), "MAE of the skill model": err[low & m].mean(),
             "mean score": score[low & m].mean(), "spread of the score": score[low & m].std()}
            for name, m in ((f"older than {days} days", old), (f"last {days} days", ~old))]
    return pd.DataFrame(rows).set_index("games (Iron to Diamond lobbies)")


def lasso_columns(df, alpha=0.0003):
    """How many columns the lasso keeps (coefficient not zero) when fitted on all rows."""
    coef = M.make_model("lasso", alpha=alpha).fit(df[list(M.FEATURES) + ["role"]], df["level"].to_numpy())["model"].coef_
    return int((coef != 0).sum()), int(len(coef))


def fig_real_accounts(table):
    fig, ax = plt.subplots(figsize=(7.5, 3.0))
    M.dot_interval(ax, [f"{i}  (n={int(n)})" for i, n in zip(table.index, table["accounts"])], table["mean_score"],
                   table["mean_score"] - 1.96 * table["sem"], table["mean_score"] + 1.96 * table["sem"],
                   xlabel="Mean score of the account (0 = an ordinary player of the lobby)\nwhiskers: 95% interval of the mean",
                   title="Score of real accounts, by current rank relative to the lobby")
    ax.axvline(0, color=eda.AXIS, linewidth=0.8)
    fig.tight_layout()
    return fig
