"""Helpers for the exploratory analysis.

Loading and cleaning the CSV tables, derived features (lobby tier, account age,
fixed-minute performance, role-adjusted scores), the statistics the analysis
reports (bootstrap intervals, permutation tests, Wilson intervals, rank
correlations, adjacent-tier AUC), and the plotting conventions: one ordinal blue
ramp for tiers, two categorical hues for two-group comparisons, hairline chrome.
"""
from __future__ import annotations

from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap
from scipy import stats
from sklearn.metrics import roc_auc_score

from .tiers import TIERS, rank_to_number

# ---- conventions -------------------------------------------------------------
TIER_ORDER = list(TIERS)
TIER_SHORT = dict(zip(TIER_ORDER, ["Iron", "Bronze", "Silver", "Gold", "Plat", "Emerald",
                                   "Diamond", "Master", "GM", "Chall"]))
# Ten tiers are too many for color alone, so the full ramp is only used where the x axis
# already names the tier and color is a redundant ordinal cue. Where color must carry the
# group (lines, scatter), use the three tier groups and GROUP_COLORS.
TIER_COLORS = dict(zip(TIER_ORDER, ["#84b9f3", "#6aabf1", "#519ced", "#338ced", "#257de0",
                                    "#2370cd", "#1b64be", "#1757ac", "#0f4a96", "#0e3d7e"]))
TIER_GROUP = {**{t: "Low (Iron to Silver)" for t in TIER_ORDER[:3]},
              **{t: "Mid (Gold to Emerald)" for t in TIER_ORDER[3:6]},
              **{t: "High (Diamond and up)" for t in TIER_ORDER[6:]}}
GROUP_ORDER = ["Low (Iron to Silver)", "Mid (Gold to Emerald)", "High (Diamond and up)"]
GROUP_COLORS = dict(zip(GROUP_ORDER, ["#84b9f3", "#257de0", "#0e3d7e"]))
ROLE_ORDER = ["TOP", "JUNGLE", "MIDDLE", "BOTTOM", "UTILITY"]
ROLE_SHORT = {"TOP": "Top", "JUNGLE": "Jungle", "MIDDLE": "Mid", "BOTTOM": "Bot", "UTILITY": "Support"}
SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac"]   # categorical slots, fixed order
INK, INK2, GRID, AXIS, SURFACE = "#191919", "#666666", "#e7e7e7", "#c2c2c2", "#ffffff"
DIVERGING = LinearSegmentedColormap.from_list("blue_gray_red", ["#1b64be", "#efefef", "#dc3c3d"])

LEVEL_CUTOFF = 50          # summoner level below which an account counts as new
REMAKE_S = 300             # games shorter than this, or flagged early surrender, are remakes
MIN_FULL_GAME_S = 15 * 60  # the fixed-minute features need the game to reach minute 15

# per-row performance features: column -> axis label
FEATURES = {
    "gold_10": "Total gold at minute 10",
    "cs_10": "CS at minute 10",
    "gold_diff_14": "Gold lead on lane opponent at 14",
    "xp_diff_14": "XP lead on lane opponent at 14",
    "dmg_share": "Share of team damage to champions",
    "kp": "Kill participation",
    "gold_pm": "Gold per minute",
    "cs_pm": "CS per minute",
    "vision_pm": "Vision score per minute",
    "downtime_cs_pm": "Downtime CS per minute",
    "obj_presence": "Share of own objectives attended",
}
INDEX_FEATURES = ["gold_10", "cs_10", "gold_diff_14", "xp_diff_14", "dmg_share", "kp", "gold_pm", "cs_pm"]


def style():
    """Matplotlib defaults: hairline chrome, left-aligned titles, no top or right spines."""
    mpl.rcParams.update({
        "figure.dpi": 110, "savefig.dpi": 110, "figure.facecolor": SURFACE, "axes.facecolor": SURFACE,
        "font.family": "sans-serif", "font.size": 10,
        "axes.edgecolor": AXIS, "axes.linewidth": 0.8, "axes.spines.top": False, "axes.spines.right": False,
        "axes.grid": True, "axes.grid.axis": "y", "grid.color": GRID, "grid.linewidth": 0.6, "grid.linestyle": "-",
        "axes.axisbelow": True, "axes.titlelocation": "left", "axes.titlesize": 11, "axes.titleweight": "bold",
        "axes.titlecolor": INK, "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
        "xtick.major.size": 0, "ytick.major.size": 0, "text.color": INK,
        "legend.frameon": False, "legend.fontsize": 9, "lines.linewidth": 2, "lines.markersize": 6,
    })


def note(ax, text):
    """Caveat printed on the chart itself, top right."""
    ax.text(1.0, 1.02, text, transform=ax.transAxes, ha="right", va="bottom", fontsize=8, color=INK2)


# ---- loading and cleaning ----------------------------------------------------
def load_tables(proc="data/processed"):
    proc = Path(proc)
    t = {name: pd.read_csv(proc / f"{name}.csv", dtype={"patch": str})
         for name in ("players", "games", "matches", "participants", "snapshots")}
    for name, col in (("games", "game_creation"), ("matches", "game_creation"), ("matches", "game_end")):
        t[name][col] = pd.to_datetime(t[name][col], utc=True, format="ISO8601")
    return t


def summary_counts(t):
    m = t["matches"]
    return pd.Series({
        "sampled players": t["players"]["player"].nunique(),
        "anchor games": len(t["games"]),
        "matches": len(m),
        "participant rows": len(t["participants"]),
        "snapshot rows": len(t["snapshots"]),
        "first game (UTC)": m["game_creation"].min().strftime("%Y-%m-%d"),
        "last game (UTC)": m["game_creation"].max().strftime("%Y-%m-%d"),
        "patches": ", ".join(sorted(m["patch"].unique())),
    })


def clean(t, remake_s=REMAKE_S):
    """Apply the cleaning rules. Returns (tables, log) where log lists each rule's effect."""
    m, p, s, g = (t[k].copy() for k in ("matches", "participants", "snapshots", "games"))
    log = []

    def record(rule, keep_matches, keep_rows=None):
        nonlocal m, p, s, g
        before_m, before_p = len(m), len(p)
        m = m[m["match_id"].isin(keep_matches)]
        p = p[p["match_id"].isin(keep_matches)]
        if keep_rows is not None:
            p = p[keep_rows.reindex(p.index, fill_value=True)]
        s = s[s["match_id"].isin(m["match_id"])]
        g = g[g["match_id"].isin(m["match_id"])]
        log.append({"rule": rule, "matches removed": before_m - len(m), "participant rows removed": before_p - len(p),
                    "matches left": len(m), "participant rows left": len(p)})

    record("ranked solo queue only (queue 420)", set(m.loc[m["queue_id"] == 420, "match_id"]))
    remakes = set(p.loc[p["early_surrender"], "match_id"]) | set(m.loc[m["duration_s"] < remake_s, "match_id"])
    record(f"drop remakes: early surrender or under {remake_s // 60} minutes", set(m["match_id"]) - remakes)
    record("drop participant rows with no assigned role", set(m["match_id"]), p["team_position"].isin(ROLE_ORDER))
    record("drop matches that no longer have 10 participant rows",
           set(p.groupby("match_id").size().loc[lambda n: n == 10].index))
    out = {"players": t["players"].copy(), "games": g, "matches": m, "participants": p, "snapshots": s}
    return out, pd.DataFrame(log)
