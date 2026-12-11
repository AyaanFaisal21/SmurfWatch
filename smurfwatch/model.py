"""Model helpers for the skill model and the smurf score.

The skill model predicts the level of a lobby (Iron = 0 to Master+ = 7) from one
player's own statistics in one game. The smurf score compares that prediction with
the prediction for the other players of the same game.

Everything that learns from data is fitted on training folds only: the role medians
that fill gaps, the role means and spreads that standardize, the model weights, the
native expectation behind the score, and the decision thresholds. The rules are L1
to L9 in docs/methodology.md.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap
from scipy import stats
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import Lasso, LinearRegression, Ridge
from sklearn.metrics import mean_absolute_error, r2_score, roc_auc_score
from sklearn.model_selection import GridSearchCV, GroupKFold, KFold
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeRegressor

from . import eda

SEED = 439
N_JOBS = -1          # parallel jobs of the tuning search; set to 1 where parallel processes are not allowed
ROLES = eda.ROLE_ORDER
LEVELS = ["Iron", "Bronze", "Silver", "Gold", "Plat", "Emerald", "Diamond", "Master+"]
LEVEL_COLORS = [eda.TIER_COLORS[t] for t in eda.TIER_ORDER[:7]] + [eda.TIER_COLORS["CHALLENGER"]]
GAP_COLORS = {1: "#84b9f3", 2: "#519ced", 3: "#257de0", 4: "#1757ac", 5: "#0e3d7e"}   # ordinal; lines are also labeled
SEQUENTIAL = LinearSegmentedColormap.from_list("white_blue", ["#f4f8fe", "#84b9f3", "#257de0", "#0e3d7e"])
MIN_GAME_S = 15 * 60

# The player's own statistics (rule L1). Rates per minute or values at a fixed minute, so
# that the length of the game is not a feature. Three groups for the ablation by feature group.
FARM = {"gold_10": "Gold at minute 10", "cs_10": "CS at minute 10", "xp_10": "XP at minute 10",
        "cs_pm": "CS per minute", "downtime_cs_pm": "Downtime CS per minute",
        "downtime_gold_pm": "Downtime gold per minute"}
VISION = {"vision_pm": "Vision score per minute", "control_wards_pm": "Control wards per minute",
          "ward_takedowns_pm": "Ward takedowns per minute"}
COMBAT = {"kp": "Kill participation", "dmg_share": "Share of team damage", "dmg_pm": "Damage per minute",
          "deaths_pm": "Deaths per minute", "gold_pm": "Gold per minute", "solo_kills_pm": "Solo kills per minute",
          "obj_presence": "Own objectives attended", "enemy_obj_presence": "Enemy objectives contested",
          "plates": "Turret plates taken"}
FEATURES = {**FARM, **VISION, **COMBAT}
GROUPS = {"farming and early economy": list(FARM), "vision": list(VISION), "combat and team play": list(COMBAT)}

# Settings searched on inner folds of the training data (rule L6).
GRIDS = {"ridge": {"alpha": [0.1, 1, 10, 100, 1000, 10000]},
         "lasso": {"alpha": [0.0003, 0.001, 0.003, 0.01, 0.03]},
         "tree": {"max_depth": [2, 4, 6, 8, 10]},
         "boosting": {"max_depth": [2, 3, 4, 6], "learning_rate": [0.03, 0.1]},
         "network": {"hidden_layer_sizes": [(32,), (64, 32)], "alpha": [1e-4, 1e-2]}}

# The rungs of the model ladder: label -> (kind, settings grid, feature columns or None for all).
LADDER = {
    "Mean of the training data": ("mean", None, None),
    "One statistic: CS per minute": ("one_stat", None, None),
    "Ridge, one slope for all roles": ("ridge_shared", GRIDS["ridge"], None),
    "Ridge, one slope per role": ("ridge", GRIDS["ridge"], None),
    "Lasso, one slope per role": ("lasso", GRIDS["lasso"], None),
    "Decision tree": ("tree", GRIDS["tree"], None),
    "Gradient boosting": ("boosting", GRIDS["boosting"], None),
    "Neural network": ("network", GRIDS["network"], None),
}


# ---- data ---------------------------------------------------------------------
def model_frame(tables=None, proc="data/processed"):
    """One row per player per game of 15 minutes or more.

    Columns: keys, the lobby level (0 to 7, the three apex tiers merged), the sampled
    player who brought the match in (the group key for the folds), the features, and the
    two inputs of the dominance rule. Inactive rows are dropped; the match stays.
    """
    t = tables if tables is not None else eda.load_tables(proc)
    c, _ = eda.clean(t)
    x = eda.add_context(c["participants"], c["games"], c["matches"], c["snapshots"])
    x = x.merge(eda.snapshot_at(c["snapshots"], 20, ["team_gold_share"]),
                left_on=["match_id", "participant_id"], right_index=True, how="left")
    inactive = (x["cs_15"] <= 10) & (x["damage_to_champions_15"] < 500)
    x = x[(x["duration_s"] >= MIN_GAME_S) & ~inactive & x["tier_idx"].notna()].reset_index(drop=True)
    minutes = x["duration_s"] / 60
    anchor_of = c["games"].groupby("match_id")["player"].first()
    f = pd.DataFrame({
        "match_id": x["match_id"], "player": x["player"], "team_id": x["team_id"],
        "role": pd.Categorical(x["team_position"].astype(str), ROLES), "champion": x["champion"], "win": x["win"],
        "summoner_level": x["summoner_level"], "lobby_tier": x["lobby_tier"],
        "level": np.minimum(x["tier_idx"], len(LEVELS) - 1).astype(int),
        "anchor": x["match_id"].map(anchor_of), "days_before_latest": x["days_before_latest"], "minutes": minutes,
        # farming and early economy
        "gold_10": x["total_gold_10"], "cs_10": x["cs_10"], "xp_10": x["xp_10"], "cs_pm": x["cs_per_min"],
        "downtime_cs_pm": x["downtime_cs_per_min"], "downtime_gold_pm": x["downtime_gold_per_min"],
        # vision
        "vision_pm": x["vision_score"] / minutes, "control_wards_pm": x["control_wards_placed"] / minutes,
        "ward_takedowns_pm": x["wards_killed"] / minutes,
        # combat and team play
        "kp": x["ch_killParticipation"], "dmg_share": x["ch_teamDamagePercentage"],
        "dmg_pm": x["damage_to_champions"] / minutes, "deaths_pm": x["deaths"] / minutes, "gold_pm": x["gold_per_min"],
        "solo_kills_pm": x["ch_soloKills"] / minutes, "obj_presence": x["objective_presence_share"],
        "enemy_obj_presence": x["enemy_objective_presence_share"], "plates": x["ch_turretPlatesTaken"],
        # inputs of the dominance rule; lane-relative, so never model features (rule L2)
        "lane_lead_14": x["gold_diff_lane_14"],
        "team_gold_share": x["team_gold_share_20"].fillna(x["team_gold_share_15"]),
    })
    f["own_game"] = f["player"] == f["anchor"]
    return f


def make_folds(df, n_splits=5, seed=SEED):
    """Fold number per row. Every match of one sampled player is in the same fold (rule L3).

    The sampled players of each level are shuffled and dealt to the folds in turn, so each
    fold holds the same number of players from every level, give or take one.
    """
    level_of = df.groupby("anchor")["level"].agg(lambda s: s.mode().iloc[0])
    rng, fold_of, dealt = np.random.default_rng(seed), {}, 0
    for _, grp in level_of.groupby(level_of):
        for a in rng.permutation(grp.index.to_numpy()):
            fold_of[a] = dealt % n_splits
            dealt += 1
    return df["anchor"].map(fold_of).to_numpy()


# ---- preprocessing and models -------------------------------------------------
class RoleDesign(BaseEstimator, TransformerMixin):
    """Turn the feature columns and the role into a model matrix. Fitted on training rows only (rule L4).

    Gaps are filled with the median of the role. Then, by mode:
      "per_role"  role indicator, and each statistic standardized inside its role, in one
                  column per role, so a linear model learns one slope per role
      "shared"    role indicator and the standardized statistics, one column each
      "raw"       role code and the filled raw values, for trees
    """

    def __init__(self, features, mode="per_role", clip=None):
        self.features = features
        self.mode = mode
        self.clip = clip

    def _values(self, X):
        return X[list(self.features)].to_numpy(dtype=float), pd.Categorical(X["role"], ROLES).codes

    def fit(self, X, y=None):
        V, r = self._values(X)
        shape = (len(ROLES), V.shape[1])
        self.median_, self.mean_, self.std_ = np.zeros(shape), np.zeros(shape), np.ones(shape)
        overall = np.nan_to_num(np.nanmedian(V, axis=0))
        for k in range(len(ROLES)):
            rows = V[r == k]
            if not len(rows):
                self.median_[k] = overall
                continue
            with np.errstate(all="ignore"):
                med = np.nanmedian(rows, axis=0)
            med = np.where(np.isnan(med), overall, med)
            filled = np.where(np.isnan(rows), med, rows)
            sd = filled.std(axis=0)
            self.median_[k], self.mean_[k], self.std_[k] = med, filled.mean(axis=0), np.where(sd > 0, sd, 1.0)
        return self

    def transform(self, X):
        V, r = self._values(X)
        V = np.where(np.isnan(V), self.median_[r], V)
        if self.mode == "raw":
            return np.column_stack([r, V])
        Z = (V - self.mean_[r]) / self.std_[r]
        if self.clip:
            Z = np.clip(Z, -self.clip, self.clip)
        onehot = np.eye(len(ROLES))[r]
        if self.mode == "shared":
            return np.hstack([onehot, Z])
        return np.hstack([onehot] + [Z * onehot[:, [k]] for k in range(len(ROLES))])

    def names(self):
        feats = list(self.features)
        if self.mode == "raw":
            return ["role"] + feats
        if self.mode == "shared":
            return list(ROLES) + feats
        return list(ROLES) + [f"{role}|{f}" for role in ROLES for f in feats]


def make_model(kind, features=None, **settings):
    """A pipeline for one rung of the ladder. `kind` is one of: mean, one_stat, ridge_shared,
    ridge, lasso, tree, boosting, network."""
    features = list(features or FEATURES)
    spec = {
        "mean": ("raw", lambda: DummyRegressor(strategy="mean")),
        "one_stat": ("per_role", lambda: LinearRegression()),
        "ridge_shared": ("shared", lambda: Ridge(alpha=settings.get("alpha", 100.0))),
        "ridge": ("per_role", lambda: Ridge(alpha=settings.get("alpha", 100.0))),
        "lasso": ("per_role", lambda: Lasso(alpha=settings.get("alpha", 0.003), max_iter=5000)),
        "tree": ("raw", lambda: DecisionTreeRegressor(max_depth=settings.get("max_depth", 6), random_state=0)),
        "boosting": ("raw", lambda: HistGradientBoostingRegressor(
            max_depth=settings.get("max_depth", 4), learning_rate=settings.get("learning_rate", 0.1),
            max_iter=settings.get("max_iter", 200), early_stopping=False, random_state=0)),
        "network": ("shared", lambda: MLPRegressor(
            hidden_layer_sizes=settings.get("hidden_layer_sizes", (64, 32)), alpha=settings.get("alpha", 1e-3),
            early_stopping=True, max_iter=300, random_state=0)),
    }[kind]
    if kind == "one_stat":
        features = ["cs_pm"]
    return Pipeline([("design", RoleDesign(features, spec[0], clip=settings.get("clip"))), ("model", spec[1]())])


def metrics(y, pred):
    return {"MAE": mean_absolute_error(y, pred), "R2": r2_score(y, pred),
            "Spearman": stats.spearmanr(y, pred).statistic if np.std(pred) > 0 else np.nan}


def run_model(kind, df, features=None, grid=None, settings=None, fold_col="fold", inner_splits=3, n_jobs=-1,
              strict_accounts=False):
    """Out-of-fold predictions of one model, and its scores per fold.

    With `grid`, the setting with the lowest validation error on grouped inner folds of the
    training data is used for that outer fold (rule L6). With `strict_accounts`, every
    training row of an account that also plays in the held-out fold is removed first.
    Returns (predictions, table).
    """
    features = list(features or FEATURES)
    X, y = df[features + ["role"]], df["level"].to_numpy(dtype=float)
    fold, groups, players = df[fold_col].to_numpy(), df["anchor"].to_numpy(), df["player"].to_numpy()
    pred, rows = np.full(len(df), np.nan), []
    for k in np.unique(fold):
        tr, te = fold != k, fold == k
        if strict_accounts:
            tr = tr & ~np.isin(players, players[te])
        model, chosen = make_model(kind, features, **(settings or {})), {}
        if grid:
            search = GridSearchCV(model, {f"model__{p}": v for p, v in grid.items()}, cv=GroupKFold(inner_splits),
                                  scoring="neg_mean_absolute_error", n_jobs=N_JOBS if n_jobs == -1 else n_jobs)
            search.fit(X[tr], y[tr], groups=groups[tr])
            model, chosen = search.best_estimator_, {p.replace("model__", ""): v for p, v in search.best_params_.items()}
        else:
            model.fit(X[tr], y[tr])
        pred[te] = model.predict(X[te])
        rows.append({"fold": k, **metrics(y[te], pred[te]), "train MAE": mean_absolute_error(y[tr], model.predict(X[tr])),
                     **chosen})
    return pred, pd.DataFrame(rows)


def ladder_table(results):
    """Mean and spread across folds for each model. `results` maps a label to a fold table."""
    rows = []
    for label, table in results.items():
        row = {"model": label, "MAE": table["MAE"].mean(), "MAE spread": table["MAE"].std(),
               "R2": table["R2"].mean(), "R2 spread": table["R2"].std(), "Spearman": table["Spearman"].mean(),
               "train MAE": table["train MAE"].mean()}
        extra = [c for c in table.columns if c not in ("fold", "MAE", "R2", "Spearman", "train MAE")]
        row["setting chosen per fold"] = "; ".join(f"{c}: {', '.join(str(v) for v in table[c])}" for c in extra)
        rows.append(row)
    return pd.DataFrame(rows).set_index("model")


def complexity_curve(kind, param, values, df, features=None):
    """Training and validation error for each value of one setting, on the outer folds."""
    features = list(features or FEATURES)
    X, y, fold = df[features + ["role"]], df["level"].to_numpy(dtype=float), df["fold"].to_numpy()
    rows = []
    for v in values:
        for k in np.unique(fold):
            tr, te = fold != k, fold == k
            model = make_model(kind, features, **{param: v}).fit(X[tr], y[tr])
            rows.append({param: "no limit" if v is None else v, "fold": k,
                         "training": mean_absolute_error(y[tr], model.predict(X[tr])),
                         "validation": mean_absolute_error(y[te], model.predict(X[te]))})
    return pd.DataFrame(rows).groupby(param, sort=False)[["training", "validation"]].agg(["mean", "std"])


def staged_curve(df, max_iter=400, step=10, **settings):
    """Training and validation error of gradient boosting after each `step` trees."""
    X, y, fold = df[list(FEATURES) + ["role"]], df["level"].to_numpy(dtype=float), df["fold"].to_numpy()
    trees, rows = np.arange(step, max_iter + 1, step), []
    for k in np.unique(fold):
        tr, te = fold != k, fold == k
        model = make_model("boosting", max_iter=max_iter, **settings).fit(X[tr], y[tr])
        Xtr, Xte = model["design"].transform(X[tr]), model["design"].transform(X[te])
        for name, data, target in (("training", Xtr, y[tr]), ("validation", Xte, y[te])):
            stages = list(model["model"].staged_predict(data))
            rows += [{"trees": t, "fold": k, "set": name, "MAE": mean_absolute_error(target, stages[t - 1])} for t in trees]
    out = pd.DataFrame(rows).pivot_table(index="trees", columns="set", values="MAE", aggfunc=["mean", "std"])
    return out.swaplevel(axis=1).sort_index(axis=1)


def learning_curve(kinds, df, fractions=(0.1, 0.2, 0.4, 0.7, 1.0), settings=None, seed=SEED):
    """Validation error against the number of sampled players in the training data."""
    X, y, fold = df[list(FEATURES) + ["role"]], df["level"].to_numpy(dtype=float), df["fold"].to_numpy()
    anchors = df.drop_duplicates("anchor").set_index("anchor")[["level", "fold"]]
    rng, rows = np.random.default_rng(seed), []
    for k in np.unique(fold):
        pool, te = anchors[anchors["fold"] != k], fold == k
        for frac in fractions:
            keep = [a for _, grp in pool.groupby("level")
                    for a in rng.choice(grp.index.to_numpy(), max(1, int(round(frac * len(grp)))), replace=False)]
            tr = df["anchor"].isin(keep).to_numpy()
            for kind in kinds:
                model = make_model(kind, **(settings or {}).get(kind, {})).fit(X[tr], y[tr])
                rows.append({"model": kind, "fraction": frac, "players": len(keep), "rows": int(tr.sum()), "fold": k,
                             "MAE": mean_absolute_error(y[te], model.predict(X[te]))})
    out = pd.DataFrame(rows)
    return out.groupby(["model", "fraction"]).agg(players=("players", "mean"), rows=("rows", "mean"),
                                                  MAE=("MAE", "mean"), spread=("MAE", "std")).reset_index()


# ---- leakage checks --------------------------------------------------------------
def others_mean(df, cols):
    """For each row, the mean of each column over the other players of the same match."""
    g, out = df.groupby("match_id"), {}
    for c in cols:
        total, count = g[c].transform("sum"), g[c].transform("count")
        out[c] = (total - df[c].fillna(0)) / (count - df[c].notna().astype(int))
    return pd.DataFrame(out, index=df.index)


def split_ablation(df, kind="boosting", seed=SEED):
    """The same model scored under three ways to split the rows."""
    schemes = {"random rows": [te for _, te in KFold(5, shuffle=True, random_state=seed).split(df)],
               "grouped by match": [te for _, te in GroupKFold(5).split(df, groups=df["match_id"])]}
    rows = []
    for label, tests in schemes.items():
        tmp = df.assign(_fold=0)
        for k, te in enumerate(tests):
            tmp.iloc[te, tmp.columns.get_loc("_fold")] = k
        _, table = run_model(kind, tmp, fold_col="_fold")
        rows.append({"split": label, "R2": table["R2"].mean(), "MAE": table["MAE"].mean()})
    _, table = run_model(kind, df)
    rows.append({"split": "grouped by sampled player", "R2": table["R2"].mean(), "MAE": table["MAE"].mean()})
    return pd.DataFrame(rows).set_index("split")


def seen_elsewhere(df):
    """True when the row's account also appears in another fold, the known gap in rule L3."""
    folds_per_player = df.groupby("player")["fold"].nunique()
    return df["player"].map(folds_per_player).to_numpy() > 1


# ---- from predictions to a score ------------------------------------------------
def lobby_reference(df, pred):
    """Mean predicted level of the other players of the same game."""
    p = pd.Series(np.asarray(pred, dtype=float), index=df.index)
    g = p.groupby(df["match_id"])
    return ((g.transform("sum") - p) / (g.transform("count") - 1)).to_numpy()


class NativeExpectation:
    """What a native player of each role is predicted to be in a lobby like this one.

    One straight line per role: the player's predicted level against the mean predicted
    level of the other players of the game. The line is fitted to the averages of each
    lobby level, not to single games. The reference of a single game is noisy, and a line
    through noisy points comes out too flat, which would push natives of low lobbies below
    zero and natives of high lobbies above it. The score of a game is the distance above
    the line in units of the native spread for the role, so a score of 2 means two spreads
    above what an ordinary player of that role shows in such a lobby.
    """

    def fit(self, ref, pred, role_codes, level, per_game=False):
        n = len(ROLES)
        self.a_, self.b_, self.sd_ = np.zeros(n), np.zeros(n), np.ones(n)
        for k in range(n):
            m = role_codes == k
            if per_game:                      # the naive fit, kept only for the calibration check
                self.b_[k], self.a_[k] = np.polyfit(ref[m], pred[m], 1)
            else:
                means = pd.DataFrame({"ref": ref[m], "pred": pred[m]}).groupby(level[m]).mean()
                self.b_[k], self.a_[k] = np.polyfit(means["ref"], means["pred"], 1)
            self.sd_[k] = (pred[m] - (self.a_[k] + self.b_[k] * ref[m])).std()
        return self

    def score(self, ref, pred, role_codes):
        return (pred - (self.a_[role_codes] + self.b_[role_codes] * ref)) / self.sd_[role_codes]


def native_scores(df, pred, per_game=False):
    """Score of every row against its own game. The expectation for a fold is fitted on the
    other folds (rule L9). Returns (scores, lobby references, {fold: expectation})."""
    pred = np.asarray(pred, dtype=float)
    ref, role, fold = lobby_reference(df, pred), df["role"].cat.codes.to_numpy(), df["fold"].to_numpy()
    level = df["level"].to_numpy()
    score, fitted = np.full(len(df), np.nan), {}
    for k in np.unique(fold):
        tr, te = fold != k, fold == k
        fitted[k] = NativeExpectation().fit(ref[tr], pred[tr], role[tr], level[tr], per_game=per_game)
        score[te] = fitted[k].score(ref[te], pred[te], role[te])
    return score, ref, fitted


def planted_scores(df, pred, ref, fitted, gap, seed=SEED):
    """Score every own game of every sampled player as if it was played `gap` levels lower.

    The player takes the seat of the same-role player in a random native game of the target
    level, from the same fold. The lobby reference is the mean prediction of the other
    players of that host game. Nothing else about the game changes, so this is a lower
    bound on what a real smurf shows.
    """
    pred, rng = np.asarray(pred, dtype=float), np.random.default_rng(seed + gap)
    role, fold, level = df["role"].cat.codes.to_numpy(), df["fold"].to_numpy(), df["level"].to_numpy()
    seats = pd.DataFrame({"fold": fold, "level": level, "role": role, "ref": ref}).groupby(["fold", "level", "role"])["ref"]
    seats = {key: grp.to_numpy() for key, grp in seats}
    rows = np.flatnonzero(df["own_game"].to_numpy() & (level >= gap))
    host = np.array([rng.choice(seats[(fold[i], level[i] - gap, role[i])]) for i in rows])
    score = np.array([fitted[fold[i]].score(h, pred[i], role[i]) for i, h in zip(rows, host)])
    return pd.DataFrame({"player": df["player"].to_numpy()[rows], "fold": fold[rows], "role": df["role"].to_numpy()[rows],
                         "level": level[rows], "target": level[rows] - gap, "gap": gap, "score": score})


def window_means(scores, n, reps=20, seed=SEED):
    """Mean score over `reps` random windows of n games for each account with n games or more."""
    rng, rows = np.random.default_rng(seed + 1000 * n), []
    for (player, fold), v in scores.groupby(["player", "fold"])["score"]:
        v = v.dropna().to_numpy()
        if len(v) >= n:
            rows += [(player, fold, rng.choice(v, n, replace=False).mean()) for _ in range(reps)]
    return pd.DataFrame(rows, columns=["player", "fold", "score"])


def variance_parts(scores, min_games=5):
    """Split the spread of native scores into a per-game part and a part that stays with the
    account. Returns (spread of one game around the account mean, persistent spread)."""
    g = scores.dropna(subset=["score"]).groupby("player")["score"]
    keep = g.size() >= min_games
    within = g.var()[keep].mean()
    between = g.mean()[keep].var() - within * (1 / g.size()[keep]).mean()
    return float(np.sqrt(within)), float(np.sqrt(max(between, 0.0)))


def predicted_auc(gap, n, slope, sd_game, sd_persistent):
    """AUC from the two-number model: signal = slope x gap, noise = spread of a window mean."""
    return stats.norm.cdf(slope * np.asarray(gap, dtype=float) / np.sqrt(2 * (sd_persistent ** 2 + sd_game ** 2 / n)))


def scored_windows(native, planted, n, fprs=(0.01, 0.05), reps=20, seed=SEED):
    """Window means for the native accounts and for each gap of planted accounts, with one
    flag column per false positive rate.

    The threshold for a fold is the 1 - rate quantile of the native windows of the other
    folds, so no account takes part in setting its own threshold (rule L9).
    Returns ({"native": table, gap: table, ...}, {rate: {fold: threshold}}).
    """
    out = {"native": window_means(native, n, reps, seed)}
    nat = out["native"]
    thr = {f: {k: float(np.quantile(nat.loc[nat["fold"] != k, "score"], 1 - f)) for k in sorted(nat["fold"].unique())}
           for f in fprs}
    for gap, table in planted.items():
        out[gap] = window_means(table, n, reps, seed + gap)
    for w in out.values():
        for f in fprs:
            w[f"flag {f:.0%}"] = w["score"].to_numpy() > w["fold"].map(thr[f]).to_numpy()
    return out, thr


def _per_account(windows, col):
    """Accounts in a fixed order and a matrix with one row of window values per account."""
    g = windows.groupby("player", sort=True)[col]
    return np.array(list(g.groups)), np.vstack([v.to_numpy() for _, v in g])


def detection_grid(native, planted, n_values=(1, 3, 5, 10), fprs=(0.01, 0.05), reps=20, n_boot=200, seed=SEED):
    """AUC, recall and realized false positive rate for each gap and window length.

    `native` holds the own-game scores of the sampled players. `planted` maps a gap to the
    planted scores of the same players. AUC compares every planted account with every
    native account. Intervals come from a bootstrap over accounts, so the games of one
    account stay together.
    """
    rng, rows = np.random.default_rng(seed), []
    for n in n_values:
        windows, _ = scored_windows(native, planted, n, fprs, reps, seed)
        nat_players, N = _per_account(windows["native"], "score")
        false_rate = {f: _per_account(windows["native"], f"flag {f:.0%}")[1].mean(axis=1) for f in fprs}
        boots = [rng.integers(0, len(nat_players), len(nat_players)) for _ in range(n_boot)]
        for gap in planted:
            if windows[gap].empty:
                continue
            pl_players, P = _per_account(windows[gap], "score")
            pair = (P[:, None, :, None] > N[None, :, None, :]).mean(axis=(2, 3))      # account against account
            where = pd.Series(np.arange(len(pl_players)), index=pl_players).reindex(nat_players).to_numpy()
            picks = [(b, where[b][~np.isnan(where[b])].astype(int)) for b in boots]
            aucs = [pair[np.ix_(pos, b)].mean() for b, pos in picks if len(pos)]
            row = {"gap": gap, "games": n, "accounts": len(pl_players), "AUC": pair.mean(),
                   "AUC lo": np.quantile(aucs, 0.025), "AUC hi": np.quantile(aucs, 0.975)}
            for f in fprs:
                tag = f"{f:.0%}"
                hit = _per_account(windows[gap], f"flag {tag}")[1].mean(axis=1)
                hits = [hit[pos].mean() for _, pos in picks if len(pos)]
                falses = [false_rate[f][b].mean() for b in boots]
                row.update({f"recall at {tag}": hit.mean(), f"recall at {tag} lo": np.quantile(hits, 0.025),
                            f"recall at {tag} hi": np.quantile(hits, 0.975), f"realized FPR at {tag}": false_rate[f].mean(),
                            f"realized FPR at {tag} lo": np.quantile(falses, 0.025),
                            f"realized FPR at {tag} hi": np.quantile(falses, 0.975)})
            rows.append(row)
    return pd.DataFrame(rows)


def detector(df, pred, gaps=range(1, 6), seed=SEED):
    """Run one set of out-of-fold skill predictions through the whole chain.

    Returns a dict: the score and lobby reference of every row, the own-game scores of the
    sampled players, the planted scores per gap, the two parts of the native spread, and
    the signal per level (mean planted score per level of gap, a line through zero).
    """
    score, ref, fitted = native_scores(df, pred)
    own = df.loc[df["own_game"], ["player", "fold", "role", "level", "match_id"]].assign(score=score[df["own_game"].to_numpy()])
    planted = {g: planted_scores(df, pred, ref, fitted, g, seed) for g in gaps}
    sd_game, sd_persistent = variance_parts(own)
    g = np.array(list(planted), dtype=float)
    mean = np.array([planted[k]["score"].mean() for k in planted])
    return {"score": score, "ref": ref, "fitted": fitted, "own": own, "planted": planted, "sd_game": sd_game,
            "sd_persistent": sd_persistent, "signal_per_level": float((g * mean).sum() / (g ** 2).sum())}


def predicted_recall(gap, n, fpr, slope, sd_game, sd_persistent):
    """Recall at a false positive rate from the two-number model."""
    sd = np.sqrt(sd_persistent ** 2 + sd_game ** 2 / np.asarray(n, dtype=float))
    return 1 - stats.norm.cdf(stats.norm.ppf(1 - fpr) - slope * np.asarray(gap, dtype=float) / sd)


def precision_at(recall, fpr, base_rate):
    """Share of flags that are right when `base_rate` of all accounts are true positives."""
    hits, false_alarms = base_rate * recall, (1 - base_rate) * fpr
    return hits / (hits + false_alarms)


def confusion_counts(recall, fpr, base_rate, population=10_000):
    """The four cells of a confusion matrix for a population with a given share of smurfs."""
    smurfs, honest = population * base_rate, population * (1 - base_rate)
    return pd.DataFrame({"flagged": [smurfs * recall, honest * fpr], "not flagged": [smurfs * (1 - recall), honest * (1 - fpr)]},
                        index=["smurf", "honest"]).round(0).astype(int)


def dominant_games(df, q=0.75):
    """The hand-written rule for one game: the gold lead on the lane opponent at minute 14 and
    the share of team gold at minute 20 are both in the top quarter for the level and role.
    The two cut points for a fold come from the rows of the other folds (rule L9)."""
    out, fold = np.zeros(len(df), dtype=bool), df["fold"].to_numpy()
    for k in np.unique(fold):
        cuts = df[fold != k].groupby(["level", "role"], observed=True)[["lane_lead_14", "team_gold_share"]].quantile(q)
        te = df[fold == k].join(cuts, on=["level", "role"], rsuffix="_cut")
        out[fold == k] = ((te["lane_lead_14"] >= te["lane_lead_14_cut"]) & (te["team_gold_share"] >= te["team_gold_share_cut"])).to_numpy()
    return out


# ---- plot helpers -----------------------------------------------------------------
def grid_heatmap(ax, table, fmt="{:.2f}", vmin=0.0, vmax=1.0, xlabel="", ylabel=""):
    """Annotated one-hue heatmap of a small table (rows down, columns across)."""
    values = table.to_numpy(dtype=float)
    ax.imshow(values, cmap=SEQUENTIAL, vmin=vmin, vmax=vmax, aspect="auto")
    ax.set_xticks(range(table.shape[1])); ax.set_yticks(range(table.shape[0]))
    ax.set_xticklabels(table.columns); ax.set_yticklabels(table.index)
    ax.set_xlabel(xlabel); ax.set_ylabel(ylabel)
    ax.grid(False)
    for i in range(values.shape[0]):
        for j in range(values.shape[1]):
            if np.isfinite(values[i, j]):
                dark = (values[i, j] - vmin) / (vmax - vmin) > 0.55
                ax.text(j, i, fmt.format(values[i, j]), ha="center", va="center", fontsize=9,
                        color="#ffffff" if dark else eda.INK)
    for side in ("left", "bottom"):
        ax.spines[side].set_visible(False)


def titles(ax, title, subtitle=None):
    """Bold title with an optional caveat line under it, both aligned to the left of the axes."""
    ax.set_title(title, pad=20 if subtitle else 8)
    if subtitle:
        ax.text(0, 1.015, subtitle, transform=ax.transAxes, ha="left", va="bottom", fontsize=8, color=eda.INK2)


def dot_interval(ax, labels, values, lo=None, hi=None, color=None, xlabel=None, title=None, fmt="{:.2f}"):
    """Horizontal dot plot with optional interval whiskers and a value label, first label on top.
    The title is aligned with the left edge of the figure, because the row labels are long."""
    y, values = np.arange(len(labels))[::-1], np.asarray(values, dtype=float)
    color = color or eda.SERIES[0]
    if lo is not None:
        ax.hlines(y, lo, hi, color=color, linewidth=1.4)
    ax.plot(values, y, "o", color=color, markersize=8, markeredgecolor=eda.SURFACE)
    right = values if hi is None else np.asarray(hi, dtype=float)
    for yy, v, r in zip(y, values, right):
        ax.annotate(fmt.format(v), (r, yy), xytext=(8, 0), textcoords="offset points", va="center", fontsize=9)
    ax.set_yticks(y); ax.set_yticklabels(labels)
    ax.set_ylim(-0.6, len(labels) - 0.4)
    ax.grid(True, axis="x"); ax.grid(False, axis="y")
    ax.margins(x=0.12)
    if xlabel:
        ax.set_xlabel(xlabel)
    if title:
        ax.figure.suptitle(title, x=0.01, ha="left", fontsize=11, fontweight="bold", color=eda.INK)
