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
