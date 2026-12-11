"""SmurfWatch: can ten games of statistics tell a smurf from an honest player?

Run the whole analysis, from the data tables to the last result:

    python run.py

The script prints every table and number of the report, section by section, and
writes every figure to the figures folder. It needs no API key. One run takes about
two minutes. results.txt holds the output of one run.
"""
import os
import time
import warnings
from pathlib import Path

import matplotlib
matplotlib.use("Agg")          # figures go to files, so the script also runs where there is no display
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from smurfwatch import eda, explore, model as M, report as R

FIGURES = Path("figures")
DATA_URL = ""                  # a direct download link to smurfwatch_data.zip; used only if the zip is not in data/
EXPECTED_ROWS = {"players": 150, "games": 2017, "matches": 2000, "participants": 20000, "snapshots": 117380, "ranks": 2853}


# ---- output helpers ---------------------------------------------------------------
def section(title):
    print(f"\n\n{'=' * 96}\n{title}\n{'=' * 96}")


def show(title, table, digits=3):
    """Print one table under a title."""
    print(f"\n{title}\n{table.round(digits).to_string()}")


def facts(title, values):
    """Print named values, one per line."""
    width = max(len(str(name)) for name in values)
    print(f"\n{title}")
    for name, value in values.items():
        text = f"{value:.4g}" if isinstance(value, (float, np.floating)) else str(value)
        print(f"  {str(name):<{width}}  {text}")


def keep(fig, name):
    """Write one figure to the figures folder."""
    R.save(fig, name, FIGURES)
    plt.close(fig)
    print(f"\n[figure] {FIGURES / name}.png")


def check(name, value, reported, tol=0.015):
    """Compare a number of this run with the number in the report. It never stops the run."""
    mark = "OK  " if abs(value - reported) <= tol else "DIFF"
    print(f"{mark} {name}: {value:.3f} here, {reported} in the report")


# ---- 1. the data ------------------------------------------------------------------
def load_data():
    """Find or unpack the tables, and test that they are complete."""
    section("1. DATA: load the tables and test them")
    data_dir = eda.fetch_data(DATA_URL)
    tables = eda.load_tables(data_dir)
    tables["ranks"] = pd.read_csv(data_dir / "ranks.csv")

    for name, rows in EXPECTED_ROWS.items():
        assert len(tables[name]) == rows, f"{name}.csv has {len(tables[name]):,} rows, expected {rows:,}. Unpack the zip again."
    matches, participants, players = tables["matches"], tables["participants"], tables["players"]
    assert matches["match_id"].is_unique, "a match appears twice"
    assert matches["queue_id"].eq(420).all(), "a match is not ranked solo queue"
    assert participants.groupby("match_id").size().eq(10).all(), "a match does not have 10 players"
    assert set(participants["match_id"]) == set(matches["match_id"]), "participants and matches do not cover the same matches"
    assert players["tier"].nunique() == 10 and players.groupby("tier").size().eq(15).all(), "the sample is not 15 players in each of 10 tiers"
    assert tables["games"]["player"].isin(players["player"]).all(), "a game belongs to a player who was not sampled"

    print(f"Data folder: {data_dir}\nAll data checks passed.")
    facts("Size of the data", eda.summary_counts(tables).to_dict())
    return data_dir, tables


def prepare(data_dir, tables):
    """Clean the tables and build the model table: one row per player per game, with the 18 features."""
    section("2. DATA: sample, cleaning, label and features")
    players, games = tables["players"], tables["games"]
    per_tier = pd.DataFrame({
        "sampled players": players.groupby("tier")["player"].nunique(),
        "matches": games.groupby("tier")["match_id"].nunique(),
        "win rate of the sampled players": games.groupby("tier")["win"].mean(),
    }).reindex(eda.TIER_ORDER)
    show("The sample by tier", per_tier.T, digits=2)
    print(f"Distinct accounts in all matches: {tables['participants']['player'].nunique():,}")

    clean, cleaning_log = eda.clean(tables)
    show("Cleaning log", cleaning_log)

    df = R.prepare(data_dir)
    print(f"\nModel table: {len(df):,} rows, {df['match_id'].nunique():,} matches, "
          f"{df['anchor'].nunique()} sampled players, {df['player'].nunique():,} accounts")
    show("Rows per level (the label: Iron = 0 to Master+ = 7)", pd.DataFrame({"rows": df.groupby("level").size().to_numpy()}, index=M.LEVELS).T)
    features = pd.DataFrame([(group, M.FEATURES[col], col, df[col].isna().mean()) for group, cols in M.GROUPS.items() for col in cols],
                            columns=["group", "feature", "column", "share missing"])
    show("The 18 features", features)

    medians, old_share, fig = explore.match_age(clean)
    show("Age and length of the matches, by lobby tier", medians.T, digits=1)
    print(f"Matches older than 60 days: {old_share:.1%}")
    keep(fig, "extra_match_age_and_length")
    return clean, df


# ---- 2. exploration ---------------------------------------------------------------
def explore_data(clean):
    """What the data says about rank before any model (report Section 3)."""
    section("3. EXPLORATION")
    x = eda.add_context(clean["participants"], clean["games"], clean["matches"], clean["snapshots"])
    x["index"] = eda.performance_index(x)

    fig, _ = eda.tier_box_by_role(x, "gold_10", "Total gold at minute 10",
                                  "Total gold at minute 10 by lobby tier, one panel per role", caveat="games that reached minute 10")
    keep(fig, "fig1_gold_at_10_by_tier_and_role")

    spearman, auc, strongest = explore.strongest_statistic(x)
    show("Rank correlation of each statistic with the lobby tier, by role", spearman, digits=2)
    print(f"Strongest pooled statistic: {strongest}")
    show("AUC of that statistic between neighbouring tiers (0.5 = no separation)", auc)

    within, share, fig = explore.new_accounts(x)
    print(f"\nNew accounts: {x['new_account'].mean():.1%} of rows; {share['IRON']:.1%} in Iron, {share['CHALLENGER']:.1%} in Challenger")
    show("New accounts against established accounts of the same lobby tier", within)
    keep(fig, "fig2_new_accounts_vs_lobby")

    numbers, fig = explore.win_counts(x, clean["games"])
    facts("Is winning evidence? Win counts of the sampled players", numbers)
    keep(fig, "extra_win_counts")
    facts("Teams with a new account", explore.team_win_rates(x))

    numbers, fig = explore.correlation(x)
    facts("Which statistics move together", numbers)
    keep(fig, "extra_correlation_of_statistics")


# ---- 3. the skill model -------------------------------------------------------------
def skill_model(df):
    """Predict the level of the lobby from one player's own statistics in one game (report Sections 4 and 5.1)."""
    section("4. SKILL MODEL: leakage rules, model ladder, bias and variance")
    folds = df.drop_duplicates("anchor").groupby(["level", "fold"]).size().unstack("fold")
    folds.index = M.LEVELS
    show("Sampled players per level and fold (a sampled player is in one fold only)", folds)

    trap, split_ablation = R.leakage_checks(df)
    show("The leakage trap: what the model is allowed to see", trap)
    show("Does the way of splitting change the score?", split_ablation)
    check("R2 from the player's own statistics", trap["R2"].iloc[0], 0.41)
    check("R2 from the averages of the other nine players", trap["R2"].iloc[1], 0.74)

    preds, fold_tables = R.run_ladder(df)
    ladder = M.ladder_table(fold_tables)
    chosen = ladder.columns[-1]                 # the settings that the inner folds chose, one per outer fold
    show("The model ladder (report Table 2)", ladder.drop(columns=chosen))
    facts("Settings chosen on the inner folds, one per outer fold", {model: text for model, text in ladder[chosen].items() if text})
    keep(R.fig_ladder(ladder), "extra_model_ladder")
    kept, total = R.lasso_columns(df)
    print(f"Lasso keeps {kept} of {total} columns.")
    check("MAE of gradient boosting", ladder.loc[R.SCORING, "MAE"], 1.51)
    check("MAE of ridge with one slope per role", ladder.loc[R.READING, "MAE"], 1.54)

    settings = {"max_depth": int(fold_tables[R.SCORING]["max_depth"].mode().iloc[0]),
                "learning_rate": float(fold_tables[R.SCORING]["learning_rate"].mode().iloc[0])}
    fig, tree_curve, _, learn_curve = R.fig_bias_variance(df, settings)
    show("Decision tree: error against depth", tree_curve.xs("mean", axis=1, level=1).T)
    show("Validation error against the number of sampled players in training",
         learn_curve.pivot(index="players", columns="model", values="MAE").T)
    keep(fig, "fig3_bias_variance")

    show("Extra loss when accounts that the model saw in training are removed", R.shared_account_check(df))

    pred, level = preds[R.SCORING], df["level"].to_numpy()
    by_level = pd.DataFrame({"mean prediction": pd.Series(pred).groupby(level).mean(),
                             "MAE": pd.Series(np.abs(pred - level)).groupby(level).mean()})
    by_level.index = M.LEVELS
    show("Gradient boosting by true level", by_level.T, digits=2)
    print(f"One true level moves the mean prediction by {np.polyfit(np.arange(8), by_level['mean prediction'], 1)[0]:.2f} levels.")
    keep(R.fig_predicted_vs_true(df, pred, R.SCORING), "fig4_predicted_vs_true")

    show("Ridge by feature group", R.feature_groups(df))
    alone, together = R.coefficient_tables(df)
    show("Each statistic alone: rank correlation with the level, by role", alone, digits=2)
    show("The statistics together: ridge coefficient, by role", together, digits=2)
    keep(R.fig_coefficients(alone, together), "extra_statistics_alone_and_together")
    return preds


# ---- 4. detection -----------------------------------------------------------------
def detection(df, preds):
    """Score every game, plant accounts from higher levels, and measure what the score catches (report Sections 5.2 to 5.4)."""
    section("5. DETECTION: planted test, thresholds, precision")
    farming_and_vision = M.GROUPS["farming and early economy"] + M.GROUPS["vision"]
    preds["Ridge, farming and vision only"], _ = M.run_model("ridge", df, features=farming_and_vision, settings={"alpha": 0.1})
    candidates = ["One statistic: CS per minute", "Ridge, farming and vision only", R.READING, R.SCORING, "Neural network"]
    dets, grids = R.run_detection(df, preds, candidates)
    det, grid = dets[R.SCORING], grids[R.SCORING]
    show("Mean honest score by level, for two ways to fit the native expectation", R.calibration_check(df, preds[R.SCORING]))

    ten = grid[grid["games"] == 10].set_index("gap")
    show("Detection with ten-game windows (report Table 3)",
         ten[["accounts", "AUC", "AUC lo", "AUC hi", "recall at 5%", "recall at 5% lo", "recall at 5% hi",
              "recall at 1%", "recall at 1% lo", "recall at 1% hi", "realized FPR at 5%", "realized FPR at 1%"]].T)
    keep(R.fig_detection(grid), "fig5_detection_grid")
    check("AUC at a gap of 3 levels, 10 games", ten.loc[3, "AUC"], 0.94)
    check("recall of the review flag at a gap of 3 levels", ten.loc[3, "recall at 5%"], 0.75)
    check("recall of the strict flag at a gap of 3 levels", ten.loc[3, "recall at 1%"], 0.42, tol=0.08)

    show("Candidate scoring models at gaps of 2, 3 and 4 levels", R.compare_detectors(grids).T)
    show("Gradient boosting minus ridge: paired bootstrap of the recall", R.paired_recall_difference(dets, R.SCORING, R.READING))

    signal, sd_game, sd_persistent = det["signal_per_level"], det["sd_game"], det["sd_persistent"]
    facts("Why more games only help so much: the noise of the honest score",
          {"signal per level of gap": signal, "spread from game to game": sd_game, "spread that stays with the account": sd_persistent})
    show("Noise of the window mean, by number of games", R.noise_summary(det).T)
    model_auc = M.predicted_auc(grid["gap"], grid["games"], signal, sd_game, sd_persistent)
    print(f"Largest difference between this noise model and the measured AUC over the 20 cells: {np.abs(model_auc - grid['AUC']).max():.3f}")
    outlook = pd.DataFrame({("limit" if n > 1000 else f"{n} games"): [float(M.predicted_recall(gap, n, 0.01, signal, sd_game, sd_persistent))
                                                                    for gap in (2, 3, 4)] for n in (10, 20, 50, 100000)},
                           index=["gap 2", "gap 3", "gap 4"])
    show("Predicted recall of the strict flag with more games", outlook, digits=2)

    for tag, name in (("5%", "Review flag"), ("1%", "Strict flag")):
        recall, fpr = ten.loc[3, f"recall at {tag}"], ten[f"realized FPR at {tag}"].iloc[0]
        counts = M.confusion_counts(recall, fpr, 0.05)
        show(f"{name}: 10,000 accounts, 5% of them smurfs three levels above their lobby (report Table 4)", counts)
        print(f"{name}: precision {counts.loc['smurf', 'flagged'] / counts['flagged'].sum():.0%}; "
              f"at a base rate of 1%: {float(M.precision_at(recall, fpr, 0.01)):.0%}")
    keep(R.fig_precision(grid), "fig6_precision_by_base_rate")
    return det


# ---- 5. error analysis --------------------------------------------------------------
def error_analysis(df, preds, det, data_dir):
    """Who is flagged by mistake, who is missed, and who is treated differently (report Sections 5.5 and 5.6)."""
    section("6. ERROR ANALYSIS: dominance, false alarms, misses, bias, real ranks")
    numbers, dominance_counts, protocols, d = R.dominance_analysis(df, det)
    facts('"He just had a good game": the dominance rule', numbers)
    show("Accounts by number of dominant games, observed against chance", dominance_counts, digits=1)
    show("Planted test with all games (A) and with dominant games only (B)", protocols)

    accounts = R.account_tables(d, det)
    facts("Accounts at the two thresholds", accounts["facts"])
    show("Honest accounts with the highest scores", accounts["top honest accounts"], digits=2)
    show("False alarms by level", accounts["false alarms by level"].T, digits=2)
    show("False alarms by role", accounts["false alarms by role"].T, digits=2)
    show("Recall by role", accounts["recall by role"].T, digits=2)

    show("New accounts against established accounts", R.account_age_view(d).T)
    show("Old games against recent games", R.old_games_check(d, preds[R.SCORING]))

    real_summary, by_distance, _ = R.real_account_check(d, data_dir)
    show("A first look at real ranks: score against current rank relative to the lobby", real_summary.T)
    keep(R.fig_real_accounts(by_distance["lobby median"]), "extra_real_accounts_first_look")


def main():
    warnings.filterwarnings("ignore")
    os.environ.setdefault("PYTHONWARNINGS", "ignore")       # the same for the parallel workers of the tuning searches
    eda.style()
    started = time.time()

    data_dir, tables = load_data()
    clean, df = prepare(data_dir, tables)
    explore_data(clean)
    preds = skill_model(df)
    det = detection(df, preds)
    error_analysis(df, preds, det, data_dir)

    print(f"\n\nDone in {(time.time() - started) / 60:.1f} minutes. The figures are in the {FIGURES} folder.")


if __name__ == "__main__":
    main()
