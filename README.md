# SmurfWatch

Can ten games of statistics tell a smurf from an honest player in League of Legends ranked solo queue?

Final project for CS 439 Introduction to Data Science (Rutgers, Fall 2026) by Ayaan Faisal.

A smurf is a strong player on a low-ranked account. Nobody outside Riot has labels for smurfs, so the project asks a question that the data can answer: does an account keep playing like a higher rank than the lobby it is in?

1. A **skill model** predicts the level of a lobby (Iron = 0 to Master+ = 7) from one player's own statistics in one game.
2. A **score** compares that prediction with the predictions for the other nine players of the same game. The score of an account is the mean over a window of games.
3. A **planted test** moves real players into lobbies of a lower level and measures how many of them the score catches at a fixed false alarm rate.

## Run it

```bash
git clone https://github.com/AyaanFaisal21/SmurfWatch.git
cd SmurfWatch
pip install -r requirements.txt
python run.py
```

`run.py` runs the whole analysis and prints every table and number of the report, section by section. It writes every figure to `figures/`. It needs no API key and no internet connection. One run takes about 2 minutes on a recent laptop.

If you do not want to run it, read `results.txt`. It is the complete output of one run, and `figures/` holds the figures of that run.

| Section of the output | What it shows |
| --- | --- |
| 1. Data | The tables load and pass the tests. |
| 2. Data | The sample by tier, the cleaning log, the label and the 18 features. |
| 3. Exploration | How the statistics move with rank, new accounts, win counts, statistics that move together. |
| 4. Skill model | The leakage trap, the model ladder, bias and variance, what the model relies on. |
| 5. Detection | The planted test by gap and number of games, the choice of model, precision at a base rate. |
| 6. Error analysis | The dominance rule, false alarms, misses, bias by role and level, a first look at real ranks. |

Lines that start with `OK` compare a number of the run with the number in the report.

## Main results

- One game says little about one player. The best model explains 41% of the variance of the lobby level (mean absolute error 1.51 levels, baseline 2.15).
- Ten games say much more. An account that plays 3 levels above its lobby separates from honest accounts with AUC 0.94. The review flag (5% false alarms) catches 75% of these accounts. The strict flag (1%) catches 42%.
- A flag is not proof. If 5% of accounts are smurfs, 41% of the review flags and 60% of the strict flags are correct.
- Ridge, gradient boosting and a neural network are close to a tie on prediction error. Gradient boosting scores the accounts, and ridge is the model that is read.

## Data

`data/smurfwatch_data.zip` holds six CSV tables from the Riot Games API (North America, ranked solo queue), as they were extracted, before cleaning and feature engineering. On the first run, `run.py` unpacks the zip into `data/processed/`. Then it tests the tables, cleans them and builds the features with pandas.

| File | Rows | One row per | Main columns |
| --- | --- | --- | --- |
| `players.csv` | 150 | sampled player | hashed id, tier, division, LP, season wins and losses |
| `games.csv` | 2,017 | sampled player and game | match id, start time, duration, patch, win, champion, position |
| `matches.csv` | 2,000 | match | match id, start and end time, duration, patch, queue, winning team |
| `participants.csv` | 20,000 | player and match | hashed id, team, position, champion, win, summoner level, end-of-game statistics, Riot challenge fields (`ch_*`) |
| `snapshots.csv` | 117,380 | player and set minute | minute 5, 10, 14, 15, 20, 25, 30: gold, XP, CS, level, damage, and the differences against the lane opponent |
| `ranks.csv` | 2,853 | looked-up account | hashed id, current tier, division, LP, season wins and losses |

- 15 players were sampled from each of the 10 tiers. Each sampled player brings in the 14 most recent ranked solo games, up to a cap of 20,000 player rows.
- The level of a lobby is the tier of the sampled player who brought the match in. Hidden matchmaking rating is not public.
- Six columns come from the collector, because they need the minute-by-minute timelines, which are too large to ship: CS and gold per minute, the two downtime rates and the two objective shares.
- Player identifiers are salted SHA-256 hashes. The tables hold no Riot IDs and no summoner names.

## Code

| File | Purpose |
| --- | --- |
| `run.py` | Runs every step in the order of the report and prints the results. |
| `smurfwatch/eda.py` | Loads and cleans the tables, builds the context of each player row, and holds the statistics and chart helpers. |
| `smurfwatch/explore.py` | The exploration steps. |
| `smurfwatch/model.py` | The features, the folds, the model ladder, the score, the planted test, the windows and the thresholds. |
| `smurfwatch/report.py` | The evaluation tables and figures. |
| `smurfwatch/tiers.py` | Maps ranks to one number scale. |
| `smurfwatch/riot_client.py`, `smurfwatch/parse.py`, `smurfwatch/collect.py` | The data collection. You do not need them to run the analysis. |
| `docs/assumptions.md` | Every simplification and assumption, with its effect on the results. |
| `docs/methodology.md` | The plan for the models and the evaluation, written before the models. |

## Libraries

NumPy, pandas, SciPy, scikit-learn and Matplotlib. Every figure is drawn with Matplotlib. Every model is a scikit-learn estimator. The code was tested with Python 3.13 on two sets of versions:

- pandas 2.3.1, NumPy 2.3.1, SciPy 1.16.2, scikit-learn 1.7.2, Matplotlib 3.10.6. The numbers in the report and in `results.txt` come from this set.
- pandas 3.1.2, NumPy 2.5.5, SciPy 1.18.1, scikit-learn 1.10.0, Matplotlib 3.11.2.

Gradient boosting and the neural network are not identical across library versions. The recall of the strict flag changes the most (0.42 on the first set, 0.47 on the second set), because one or two accounts set that threshold. The report gives its interval.

## Collect the data again

This step is optional. It needs a Riot API key in a file named `.env` (`RIOT_API_KEY=...`), and it takes hours because of the rate limit of the key.

```bash
python -m smurfwatch.collect --players-per-tier 15 --games-per-player 14 --pages 3 --max-entries 20000
```

```bash
python -m smurfwatch.collect --stage ranks
```

## Legal note

Data: Riot Games API. SmurfWatch isn't endorsed by Riot Games and doesn't reflect the views or opinions of Riot Games or anyone officially involved in producing or managing Riot Games properties. Riot Games, and all associated properties are trademarks or registered trademarks of Riot Games, Inc.
