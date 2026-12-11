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


# ---- derived features --------------------------------------------------------
def lobby_tier(games):
    """match_id -> tier of the sampled player who brought the match in (mode when there are two)."""
    return games.groupby("match_id")["tier"].agg(lambda x: x.mode().iloc[0])


def snapshot_at(s, minute, cols=("total_gold", "cs", "xp", "level", "gold_diff_lane", "xp_diff_lane",
                                 "cs_diff_lane", "team_gold_share", "damage_to_champions")):
    """Snapshot columns at one minute, indexed by (match_id, participant_id), suffixed with the minute."""
    x = s[s["minute"] == minute].set_index(["match_id", "participant_id"])[list(cols)]
    return x.add_suffix(f"_{minute}")


def add_context(p, g, m, s, level_cutoff=LEVEL_CUTOFF):
    """Participant rows plus lobby tier, tier index and group, anchor flag, account-age flag,
    match patch and length, and the fixed-minute performance features."""
    x = p.merge(m[["match_id", "patch", "duration_s", "game_creation"]], on="match_id", how="left")
    x["lobby_tier"] = x["match_id"].map(lobby_tier(g))
    x["tier_idx"] = x["lobby_tier"].map({t: i for i, t in enumerate(TIER_ORDER)})
    x["tier_group"] = pd.Categorical(x["lobby_tier"].map(TIER_GROUP), GROUP_ORDER)
    x["is_anchor"] = x["player"].isin(set(g["player"]))
    x["new_account"] = x["summoner_level"] < level_cutoff
    x["account"] = np.where(x["new_account"], f"new (level < {level_cutoff})", f"established (level >= {level_cutoff})")
    x["team_position"] = pd.Categorical(x["team_position"], ROLE_ORDER)
    x["lobby_tier"] = pd.Categorical(x["lobby_tier"], TIER_ORDER)
    for minute in (10, 14, 15):
        x = x.merge(snapshot_at(s, minute), left_on=["match_id", "participant_id"], right_index=True, how="left")
    x["gold_10"], x["cs_10"] = x["total_gold_10"], x["cs_10"]
    x["gold_diff_14"], x["xp_diff_14"] = x["gold_diff_lane_14"], x["xp_diff_lane_14"]
    x["dmg_share"], x["kp"], x["vision_pm"] = x["ch_teamDamagePercentage"], x["ch_killParticipation"], x["ch_visionScorePerMinute"]
    x["downtime_cs_pm"], x["obj_presence"] = x["downtime_cs_per_min"], x["objective_presence_share"]
    x["gold_pm"], x["cs_pm"] = x["gold_per_min"], x["cs_per_min"]
    x["days_before_latest"] = (x["game_creation"].max() - x["game_creation"]).dt.days
    return x


def z_within(df, cols, by=("lobby_tier", "team_position"), min_n=5):
    """Standardize each column inside each group. Groups smaller than min_n give NaN."""
    grp = df.groupby(list(by), observed=True)
    out = {}
    for c in cols:
        mu, sd, n = grp[c].transform("mean"), grp[c].transform("std"), grp[c].transform("count")
        z = (df[c] - mu) / sd
        z[(n < min_n) | (sd == 0)] = np.nan
        out[c + "_z"] = z
    return pd.DataFrame(out, index=df.index)


def performance_index(df, cols=INDEX_FEATURES, by=("lobby_tier", "team_position"), min_features=4):
    """Mean of the within-lobby, within-role z-scores. Positive means above the lobby's norm for the role."""
    z = z_within(df, cols, by)
    idx = z.mean(axis=1)
    idx[z.notna().sum(axis=1) < min_features] = np.nan
    return idx


def team_table(x):
    """One row per team per match: win, lobby tier, whether it fields a new account."""
    agg = x.groupby(["match_id", "team_id"], observed=True).agg(
        win=("win", "first"), lobby_tier=("lobby_tier", "first"), tier_group=("tier_group", "first"),
        n_new=("new_account", "sum"), n_rows=("new_account", "size")).reset_index()
    agg["has_new"] = agg["n_new"] > 0
    return agg


def anchor_table(x, g):
    """Per sampled player: rank, games, win rate, mean and spread of the performance index, champion breadth."""
    a = x[x["is_anchor"]].copy()
    a["index"] = performance_index(x).loc[a.index]
    per = a.groupby("player").agg(games=("match_id", "nunique"), wins=("win", "sum"),
                                  mean_index=("index", "mean"), sd_index=("index", "std"),
                                  champions=("champion", "nunique"), level=("summoner_level", "max")).reset_index()
    rank = g.groupby("player").first()[["tier", "division", "lp"]]
    per = per.merge(rank, left_on="player", right_index=True, how="left")
    per["rank_number"] = [rank_to_number(t, d, lp) for t, d, lp in zip(per["tier"], per["division"], per["lp"])]
    per["win_rate"] = per["wins"] / per["games"]
    per["champion_breadth"] = per["champions"] / per["games"]
    per["tier"] = pd.Categorical(per["tier"], TIER_ORDER)
    return per.sort_values("rank_number")


# ---- statistics ----------------------------------------------------------------
def bootstrap_ci(x, stat=np.mean, n_boot=2000, alpha=0.05, seed=439):
    x = np.asarray(pd.Series(x).dropna(), dtype=float)
    if len(x) < 2:
        return (np.nan, np.nan)
    rng = np.random.default_rng(seed)
    draws = stat(rng.choice(x, size=(n_boot, len(x)), replace=True), axis=1)
    return tuple(np.quantile(draws, [alpha / 2, 1 - alpha / 2]))


def permutation_test(a, b, n_perm=5000, seed=439):
    """Two-sided permutation test of the difference in means, a minus b."""
    a, b = (np.asarray(pd.Series(v).dropna(), dtype=float) for v in (a, b))
    if len(a) < 2 or len(b) < 2:
        return np.nan, np.nan
    observed = a.mean() - b.mean()
    pooled = np.concatenate([a, b])
    rng = np.random.default_rng(seed)
    count = 0
    for _ in range(n_perm):
        rng.shuffle(pooled)
        count += abs(pooled[:len(a)].mean() - pooled[len(a):].mean()) >= abs(observed)
    return observed, (count + 1) / (n_perm + 1)


def wilson_ci(k, n, z=1.96):
    if n == 0:
        return (np.nan, np.nan)
    p = k / n
    centre = (p + z * z / (2 * n)) / (1 + z * z / n)
    half = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return centre - half, centre + half


def spearman_table(x, cols=FEATURES, by_role=True):
    """Spearman correlation of each feature with the lobby tier index, pooled and per role."""
    rows = []
    for c in cols:
        d = x[[c, "tier_idx", "team_position"]].dropna()
        row = {"feature": FEATURES.get(c, c), "pooled": stats.spearmanr(d[c], d["tier_idx"]).statistic}
        if by_role:
            for r in ROLE_ORDER:
                dr = d[d["team_position"] == r]
                row[ROLE_SHORT[r]] = stats.spearmanr(dr[c], dr["tier_idx"]).statistic if len(dr) > 10 else np.nan
        rows.append(row)
    return pd.DataFrame(rows).set_index("feature")


def adjacent_tier_auc(x, col, role=None):
    """How well one feature separates each tier from the next one up (AUC, higher tier = positive)."""
    d = x if role is None else x[x["team_position"] == role]
    rows = []
    for lo, hi in zip(TIER_ORDER[:-1], TIER_ORDER[1:]):
        a = d.loc[d["lobby_tier"] == lo, col].dropna()
        b = d.loc[d["lobby_tier"] == hi, col].dropna()
        if len(a) < 10 or len(b) < 10:
            continue
        y = np.r_[np.zeros(len(a)), np.ones(len(b))]
        rows.append({"lower": TIER_SHORT[lo], "upper": TIER_SHORT[hi], "AUC": roc_auc_score(y, np.r_[a, b]),
                     "n lower": len(a), "n upper": len(b)})
    return pd.DataFrame(rows)


def partial_spearman(x, col, control="gold_pm"):
    """Spearman of col with tier index, raw and after removing a linear effect of the control, per role."""
    rows = []
    for r in ROLE_ORDER:
        d = x.loc[x["team_position"] == r, [col, control, "tier_idx"]].dropna()
        if len(d) < 20:
            continue
        raw = stats.spearmanr(d[col], d["tier_idx"]).statistic
        resid_col = d[col] - np.polyval(np.polyfit(d[control], d[col], 1), d[control])
        resid_tier = d["tier_idx"] - np.polyval(np.polyfit(d[control], d["tier_idx"], 1), d[control])
        rows.append({"role": ROLE_SHORT[r], "raw rho": raw, f"rho given {control}": stats.spearmanr(resid_col, resid_tier).statistic, "n": len(d)})
    return pd.DataFrame(rows).set_index("role")


def binned_means(x, y, bins):
    """Mean of y per bin of x with bootstrap intervals."""
    d = pd.DataFrame({"x": x, "y": y}).dropna()
    d["bin"] = pd.cut(d["x"], bins)
    rows = []
    for b, grp in d.groupby("bin", observed=True):
        lo, hi = bootstrap_ci(grp["y"])
        rows.append({"bin": b, "x_mid": grp["x"].median(), "mean": grp["y"].mean(), "lo": lo, "hi": hi, "n": len(grp)})
    return pd.DataFrame(rows)


def trajectory(s_ctx, value, group_col, groups):
    """Mean and normal-approximation 95% band of value per minute per group."""
    rows = []
    for gname in groups:
        d = s_ctx[s_ctx[group_col] == gname]
        for minute, grp in d.groupby("minute"):
            v = grp[value].dropna()
            if len(v) < 5:
                continue
            se = v.std(ddof=1) / np.sqrt(len(v))
            rows.append({group_col: gname, "minute": minute, "mean": v.mean(), "lo": v.mean() - 1.96 * se,
                         "hi": v.mean() + 1.96 * se, "n": len(v)})
    return pd.DataFrame(rows)


# ---- plots -------------------------------------------------------------------
def _tier_axis(ax, present, rotate=0):
    ax.set_xticks(range(len(present)))
    ax.set_xticklabels([TIER_SHORT[t] for t in present], fontsize=8, rotation=rotate,
                       ha="right" if 0 < rotate < 90 else "center")
    ax.set_xlim(-0.6, len(present) - 0.4)


def tier_box(ax, df, col, ylabel=None, tiers=TIER_ORDER, show_n=True, rotate=0):
    """Thin box plots of one column by lobby tier, colored by the ordinal ramp, no outlier dots."""
    present = [t for t in tiers if (df["lobby_tier"] == t).any()]
    data = [df.loc[df["lobby_tier"] == t, col].dropna().values for t in present]
    bp = ax.boxplot(data, positions=range(len(present)), widths=0.55, showfliers=False, patch_artist=True,
                    medianprops={"color": INK, "linewidth": 1.4}, whiskerprops={"color": AXIS, "linewidth": 1},
                    capprops={"color": AXIS, "linewidth": 1}, boxprops={"linewidth": 0})
    for patch, t in zip(bp["boxes"], present):
        patch.set_facecolor(TIER_COLORS[t]); patch.set_alpha(0.9)
    _tier_axis(ax, present, rotate)
    if show_n:
        for i, d in enumerate(data):
            ax.text(i, -0.02, f"n={len(d):,}", transform=ax.get_xaxis_transform(), ha="center", va="top",
                    fontsize=6.5, color=INK2)
        ax.tick_params(axis="x", pad=12)
    if ylabel:
        ax.set_ylabel(ylabel)
    return present


def tier_box_by_role(df, col, ylabel, title, roles=ROLE_ORDER, sharey=True, caveat=None):
    fig, axes = plt.subplots(1, len(roles), figsize=(3.0 * len(roles), 3.6), sharey=sharey)
    for ax, r in zip(axes, roles):
        d = df[df["team_position"] == r]
        tier_box(ax, d, col, ylabel if ax is axes[0] else None, show_n=False, rotate=90)
        ax.set_title(f"{ROLE_SHORT[r]}  (n={d[col].notna().sum():,})", fontsize=10, fontweight="normal", color=INK2)
    fig.suptitle(title, x=0.01, ha="left", fontsize=11, fontweight="bold")
    if caveat:
        fig.text(0.99, 0.95, caveat, ha="right", va="bottom", fontsize=8, color=INK2)
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    return fig, axes


def two_group_bars(ax, table, value_col, lo_col, hi_col, label_col, color=SERIES[0], ylabel=None):
    """Bars with interval whiskers for one measure across ordered categories."""
    y = table[value_col].values
    ax.bar(range(len(table)), y, color=color, width=0.6, alpha=0.9)
    ax.errorbar(range(len(table)), y, yerr=[y - table[lo_col].values, table[hi_col].values - y],
                fmt="none", ecolor=INK, elinewidth=1, capsize=3)
    ax.set_xticks(range(len(table)))
    ax.set_xticklabels(table[label_col], fontsize=8)
    if ylabel:
        ax.set_ylabel(ylabel)


def heatmap(ax, corr, labels):
    im = ax.imshow(corr, cmap=DIVERGING, vmin=-1, vmax=1)
    ax.set_xticks(range(len(labels))); ax.set_yticks(range(len(labels)))
    ax.set_xticklabels(labels, rotation=45, ha="right", fontsize=8); ax.set_yticklabels(labels, fontsize=8)
    ax.grid(False)
    for i in range(len(labels)):
        for j in range(len(labels)):
            v = corr[i, j]
            ax.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=7,
                    color="#ffffff" if abs(v) > 0.6 else INK)
    cb = ax.figure.colorbar(im, ax=ax, fraction=0.04, pad=0.02)
    cb.outline.set_visible(False)
    cb.ax.tick_params(labelsize=8, length=0)
    return im


# ---- finding the data ----------------------------------------------------------
DATA_ZIP = "smurfwatch_data.zip"
TABLE_NAMES = ("players", "games", "matches", "participants", "snapshots", "ranks")


def find_data(places=("data/processed", "../data/processed", "data", "../data", ".")):
    """The first folder in `places` that holds all the CSV tables, or None."""
    for place in places:
        if all((Path(place) / f"{name}.csv").exists() for name in TABLE_NAMES):
            return Path(place)
    return None


def fetch_data(url="", zip_name=DATA_ZIP):
    """Return the folder that holds the CSV tables.

    1. If the tables are already unpacked, use them.
    2. Else unpack `zip_name` from `data/`, `../data/`, this folder or the folder above.
    3. Else download the zip from `url` (a direct download link) into `data/` and unpack it.
    """
    import zipfile
    found = find_data()
    if found is not None:
        return found
    archive = next((Path(place) / zip_name for place in ("data", "../data", ".", "..") if (Path(place) / zip_name).exists()), None)
    if archive is None and url:
        import urllib.request
        Path("data").mkdir(exist_ok=True)
        archive = Path("data") / zip_name
        print(f"Downloading {zip_name} ...")
        urllib.request.urlretrieve(url, archive)
    if archive is None:
        raise FileNotFoundError(f"The data tables were not found. Put {zip_name} in the data folder, or set DATA_URL "
                                "to a direct download link. README.md has the steps.")
    if not zipfile.is_zipfile(archive):
        raise ValueError(f"{archive} is not a zip file. If it came from a link, the link is not a direct download link. "
                         "README.md has the steps.")
    with zipfile.ZipFile(archive) as z:
        z.extractall(archive.parent)
    found = find_data((archive.parent / "processed", archive.parent))
    if found is None:
        raise FileNotFoundError(f"{archive} was unpacked, but the CSV tables are not in it.")
    return found
