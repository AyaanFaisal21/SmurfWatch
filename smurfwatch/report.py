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
