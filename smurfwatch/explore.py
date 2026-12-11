"""The exploration steps of the report.

Each function does one step on the cleaned player rows and returns its numbers and,
where there is one, its figure. run.py prints the numbers and saves the figures.
"""
from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

from . import eda


def match_age(clean):
    """Age and length of the matches by lobby tier: (medians, share older than 60 days, figure)."""
    matches = clean["matches"].copy()
    matches["lobby_tier"] = matches["match_id"].map(eda.lobby_tier(clean["games"]))
    matches["days_before_latest"] = (matches["game_creation"].max() - matches["game_creation"]).dt.days
    matches["minutes"] = matches["duration_s"] / 60

    fig, axes = plt.subplots(1, 2, figsize=(12, 3.8))
    eda.tier_box(axes[0], matches, "days_before_latest", "Days before the newest match")
    axes[0].set_title("Age of each match, by lobby tier")
    eda.tier_box(axes[1], matches, "minutes", "Minutes")
    axes[1].set_title("Game length, by lobby tier")
    fig.tight_layout()

    medians = matches.groupby("lobby_tier")[["days_before_latest", "minutes"]].median().reindex(eda.TIER_ORDER)
    medians.columns = ["median days before the newest match", "median game length in minutes"]
    return medians, (matches["days_before_latest"] > 60).mean(), fig


def strongest_statistic(x):
    """Rank correlation of each statistic with the lobby tier, and how well the strongest
    statistic separates neighbouring tiers: (correlations, AUC table, one-line summary)."""
    spearman = eda.spearman_table(x)
    best = spearman["pooled"].abs().idxmax()
    best_col = next(k for k, v in eda.FEATURES.items() if v == best)
    best_role_short = spearman.loc[best, list(eda.ROLE_SHORT.values())].abs().idxmax()
    best_role = next(k for k, v in eda.ROLE_SHORT.items() if v == best_role_short)

    auc = eda.adjacent_tier_auc(x, best_col).set_index(["lower", "upper"])["AUC"].rename("all roles").to_frame()
    auc[best_role_short + " only"] = eda.adjacent_tier_auc(x, best_col, role=best_role).set_index(["lower", "upper"])["AUC"]
    summary = f"{best} (rho = {spearman.loc[best, 'pooled']:.2f}); strongest role for it: {best_role_short}"
    return spearman, auc, summary


def new_accounts(x):
    """New accounts against established accounts of the same lobby tier, on the performance
    index: (table, share of new accounts by tier, figure)."""
    share = x.groupby("lobby_tier", observed=True)["new_account"].mean()
    rows = []
    for tier, grp in x.groupby("lobby_tier", observed=True):
        new, est = grp.loc[grp["new_account"], "index"], grp.loc[~grp["new_account"], "index"]
        diff, p = eda.permutation_test(new, est)
        lo, hi = eda.bootstrap_ci(new)
        rows.append({"lobby tier": eda.TIER_SHORT[tier], "n new": int(new.notna().sum()), "n established": int(est.notna().sum()),
                     "mean index, new": new.mean(), "mean index, established": est.mean(), "difference": diff,
                     "permutation p": p, "lo": lo, "hi": hi})
    within = pd.DataFrame(rows)

    fig, ax = plt.subplots(figsize=(9, 3.6))
    ax.axhline(0, color=eda.AXIS, linewidth=0.8)
    ax.errorbar(range(len(within)), within["mean index, new"],
                yerr=[within["mean index, new"] - within["lo"], within["hi"] - within["mean index, new"]],
                fmt="o", color=eda.SERIES[0], elinewidth=1.2, capsize=3, markersize=7, markeredgecolor=eda.SURFACE)
    ax.set_xticks(range(len(within)))
    ax.set_xticklabels(within["lobby tier"], fontsize=8)
    ax.set_ylabel("Mean performance index of new accounts")
    ax.set_title("New accounts against their own lobby, by tier")
    eda.note(ax, "0 = the lobby's norm for the role; whiskers: 95% bootstrap")
    fig.tight_layout()
    return within.drop(columns=["lo", "hi"]), share, fig


def win_counts(x, games):
    """Win counts of the sampled players against a fair coin: (numbers, figure)."""
    anchors = eda.anchor_table(x, games)
    full = anchors[anchors["games"] == 14]
    ks = np.arange(0, 15)
    observed = full["wins"].value_counts().reindex(ks, fill_value=0)
    expected = len(full) * stats.binom.pmf(ks, 14, 0.5)

    fig, ax = plt.subplots(figsize=(9, 3.4))
    ax.bar(ks, observed.values, width=0.7, color=eda.SERIES[0], alpha=0.9, label="sampled players observed")
    ax.plot(ks, expected, "o", color=eda.INK, markersize=6, markeredgecolor=eda.SURFACE, label="Binomial(14, 0.5) expectation")
    ax.set_xticks(ks)
    ax.set_xlabel("Wins in the 14 most recent ranked games")
    ax.set_ylabel("Number of sampled players")
    ax.set_title("Win counts of the sampled players against the chance expectation")
    ax.legend(loc="upper left")
    fig.tight_layout()

    enough = anchors[anchors["games"] >= 10]
    x2 = (((enough["wins"] - enough["games"] * 0.5) ** 2) / (enough["games"] * 0.25)).sum()
    numbers = {
        "sampled players with 14 games": len(full),
        "players at 11 wins or more, observed": int((full["wins"] >= 11).sum()),
        "players at 11 wins or more, expected from chance": len(full) * stats.binom.sf(10, 14, 0.5),
        "players with 10 games or more": len(enough),
        "dispersion against a fair coin, chi-square": x2,
        "dispersion against a fair coin, p": stats.chi2.sf(x2, len(enough)),
    }
    return numbers, fig


def team_win_rates(x):
    """Win rate of teams with a new account against the other teams."""
    teams = eda.team_table(x)
    ct = pd.crosstab(teams["has_new"], teams["win"]).reindex(index=[True, False], columns=[True, False], fill_value=0)
    return {
        "games of teams with a new account": int(ct.loc[True].sum()),
        "win rate of teams with a new account": ct.loc[True, True] / ct.loc[True].sum(),
        "win rate of the other teams": ct.loc[False, True] / ct.loc[False].sum(),
        "chi-square p": stats.chi2_contingency(ct.values)[1],
    }


def correlation(x):
    """Correlation between the statistics after the role and the tier are removed: (numbers, figure)."""
    cols = list(eda.FEATURES)
    z = eda.z_within(x, cols)
    z.columns = cols
    corr = z.corr(method="spearman").values

    fig, ax = plt.subplots(figsize=(8.5, 7))
    eda.heatmap(ax, corr, cols)
    ax.set_title("Spearman correlation of role-and-tier adjusted statistics")
    fig.tight_layout()

    farm = [cols.index(c) for c in ("cs_10", "cs_pm", "downtime_cs_pm")]
    farm_block = [corr[i, j] for i in farm for j in farm if i < j]
    vision = cols.index("vision_pm")
    numbers = {
        "farming statistics, lowest correlation with each other": min(farm_block),
        "farming statistics, highest correlation with each other": max(farm_block),
        "vision score per minute, largest correlation with another statistic": np.abs(np.delete(corr[vision], vision)).max(),
    }
    return numbers, fig
