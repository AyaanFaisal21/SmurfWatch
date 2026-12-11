# Methodology and evaluation plan

**Status (2026-12-10).** This file is the plan that was written before the models. The numbers in it are preliminary. The final numbers are in `results.txt`.

This is the plan for rubric sections 3.4 (methodology and algorithm selection) and 3.5 (model evaluation and interpretation). It was written on 2026-12-10, before any final model. Numbers marked *preliminary* come from two scratch probes on 79 and 88 percent of the final data. The final notebook replaces every one of them. Every simplification named here has an entry in `assumptions.md`.

## 1. Make the problem possible

"Detect smurfs" has no answer as stated. There are no labels, the hidden rating is not public, and players do not agree on what a smurf is. We replace it with a question that data can answer:

> Over a window of an account's recent ranked games, do the player's own statistics look like those of players several tiers above the other nine players in those games?

- **Unit.** One account over a window of n games. One game is too noisy.
- **Output.** One score per account, then two thresholds. A low threshold flags the account for faster rank placement, which is cheap to get wrong. A high threshold stands for a ban, which is expensive to get wrong.
- **Success.** Not "we catch smurfs". Success is a measured map of where detection works: how recall changes with the tier gap and the number of games, at a stated false positive rate.

Context to verify and cite before the report: Riot has said publicly that it moves suspected smurfs to their real skill level faster. That is the cheap action above.

## 2. Four kinds of account

| Kind | What the lobby sees | Can we separate it? |
| --- | --- | --- |
| Smurf on a new account | Far above the lobby, game after game | Yes, this is the target. New account, few season games, high win rate. |
| Borrowed or bought account | An old account that suddenly plays far above its history | No. It needs the account's own past. Out of scope (A3). |
| Real climber | Above the lobby for a while: improving, placed too low, or back after decay | Partly. An old account with many season games points to a climber. The lobby is affected in the same way. |
| Native on a hot streak | Above the lobby for a few games, then back to normal | Yes, if the player's fundamentals stay at the lobby's level. This is the false-ban risk. |

## 3. Where the truth comes from

No single source is ground truth. Each one below answers a different question.

**3.1 Lobby level, for the skill model.** The regression target is the level of the lobby: Iron = 0 to Master+ = 7. Master, Grandmaster and Challenger are one level because they share lobbies (A9).

**3.2 Planted smurfs, for exact precision and recall.** We take real games of players from level T+k and score them as if they were played in a level T lobby. We know the truth, so the confusion matrix is exact, and we control the gap k and the window n.

The objection: a Diamond player against Diamond opponents looks ordinary, so the transplanted game looks ordinary too. The probe agrees, and three consequences follow.
- Features that compare a player with the opponent, such as the gold lead in lane, average zero in every lobby. They cannot show a tier gap after a transplant. Only the player's own statistics can.
- The transplant cannot show how the player would dominate the weaker lobby. It is a lower bound on what a real smurf shows.
- Selecting games where the planted player dominated makes the positives look like real smurfs, who are noticed when they do well. But a score built on dominance then finds the positives only because we selected them on dominance. *Preliminary*: such a score separates dominant planted games from all natives with AUC 0.87 at a gap of 2 levels and 0.87 at a gap of 4. It does not react to the gap, so it reads the selection and not the skill.

So there are two protocols, and the report gives both.
- *Protocol A, no selection.* Positives are all games of the planted accounts. Negatives are all natives. This is the conservative number.
- *Protocol B, dominant against dominant.* Positives are the planted players' dominant games. Negatives are natives' dominant games, selected in the same way. This is the ban question: an account is crushing its lobby, so is it a hot streak or a higher-tier player? *Preliminary*: the skill score still separates the two, AUC 0.67 at a gap of 2 and 0.81 at a gap of 4 for one game. Those values are almost the same as in protocol A, so dominance does not confuse the score.

**3.3 Real accounts, from rank lookups.** For matches from the last 60 days we look up the current rank and season record of all ten players. The lobby's level is the median of the ten ranks. Two tests use this.
- *Rank inside the lobby.* Ten players share one game, so the context is the same for all of them. Does the score put the higher-ranked players of the game on top? This test holds the lobby fixed. It is the direct answer to the confound in section 4.
- *Out-of-place accounts.* An account whose current rank is two or more tiers above the lobby's median. We have no rank history, so the account either climbed after the game or was above the lobby on the game day, for example in a duo. Context splits these accounts into three rows that the report shows separately: smurf-like (summoner level below the cutoff, few season games, season win rate of 60 percent or more), regular climber (old account, many season games), and ambiguous.

One game per account is too little for a windowed detector, and most accounts appear once in our tables. Follow-up step after the lookups: fetch about 10 games for each out-of-place account and for a matched account from the same game, about 20 API calls per account.

**3.4 Known smurfs, as case studies.** A few publicly documented climb accounts are certain positives. They are too few for a rate. We report how many of them the detector flags and after how many games. This needs the Riot IDs of such accounts. Only a hash is stored.

## 4. The confound, the features and the leakage rules

**The confound.** For a native player, skill and lobby are the same number. The model learns what players of each level do in lobbies of that level. It has never seen a Diamond player in a Gold lobby. Native data alone cannot separate "the player is strong" from "the game was a high-level game". Four checks bound the problem.
- Pace does not give the level away. *Preliminary*: game length and kills per minute predict the level with R squared below zero.
- Game context is a small part of the error. *Preliminary*: 9 percent of the model's error is common to all ten players of a game.
- Statistics that depend on the team are the risk. *Preliminary*: farming and vision alone reach R squared 0.34 of the full 0.40. Kill participation, damage, deaths and objectives add 0.06. Detection is reported with and without that group.
- The rank-inside-the-lobby test of section 3.3 removes the confound for real accounts.

**Features.** The player's own statistics, per minute or at a fixed minute: CS, gold and XP at minute 10, CS, gold and damage per minute, vision per minute, control wards, downtime farming, kill participation, share of team damage, deaths per minute and objective presence.

| Rule | Leak it prevents |
| --- | --- |
| L1. Own statistics only. No game length, patch, date, champion, or numbers of the other nine players. | A model that recognizes the lobby and not the player. *Preliminary*: a model that sees only the averages of the other nine players predicts the level with R squared 0.71. A model that sees only the player reaches 0.40. |
| L2. Lane-relative features stay out of the skill model. | They are mirrored between the two laners of a match and carry no tier signal by construction. |
| L3. All matches of one sampled player go to the same fold. | Rows of one match share the label, and a player's games share a style. |
| L4. Scalers, imputation and role terms are fitted on the training folds only. | Test information in the preprocessing. |
| L5. No normalization inside lobby level for model features. | Using the label to build a feature. |
| L6. Tuning happens inside the training folds. | Picking settings on the test data. |
| L7. A planted or follow-up account is scored only by a model that never trained on its games. | A model that has already seen the account at its true level. |
| L8. Label variables (rank, summoner level, season record) are never features. | Circular labels in the real-account checks. |
| L9. Decision thresholds are set on training accounts and applied unchanged to test accounts. | A false positive rate that is only true on the data that set it. |

We also measure leakage instead of only avoiding it. The same model is scored under three splits: random rows, grouped by match, grouped by sampled player. *Preliminary*: R squared 0.407, 0.406 and 0.401. The gap is small because of rule L1. One residual is known: in Master+ the same accounts recur under several sampled players, so rule L3 is not complete there. We report errors for seen and unseen accounts separately.

## 5. Models

**Stage 1, skill model.** Predict the lobby level from one game's own statistics. Each model is in the ladder because it tests one tradeoff.

| Model | Why it is here | Tradeoff it tests | *Preliminary* error in levels (MAE), R squared |
| --- | --- | --- | --- |
| Mean of the training data | Floor | none | 2.16, 0.00 |
| One feature: CS per minute, one slope per role | What one statistic can do | none | 1.87, 0.19 |
| Ridge and lasso regression with role-by-stat terms | Course core. Readable coefficients. | Bias against variance through the penalty | 1.59, 0.38 |
| Decision tree | Course core. Readable rules. | Depth: shallow trees underfit, deep trees memorize | 1.74, 0.27 at depth 6 |
| Gradient boosting | Thresholds and interactions without hand-made terms | Accuracy against interpretability | 1.56, 0.40 |
| Neural network, two hidden layers | Covered in class. Most flexible. | Does flexibility pay on 20,000 rows of tabular data? | 1.53, 0.41 |

Three readings of the preliminary numbers.
- The tree shows the textbook curve. From depth 2 to unlimited depth the training error falls from 1.84 to 0.00, and the validation error goes 1.91, 1.80, 1.74, 1.79, 2.08. The unlimited tree memorizes the training data and is worse than the mean.
- Ridge without role terms reaches about 0.28. With one slope per role it reaches 0.38. Most of what looked nonlinear is the role.
- Ridge, boosting and the network are within 0.03 of each other. Three very different models hit the same ceiling, so the limit is the noise in one game and not the model.

Selection rule, fixed in advance: a difference smaller than the spread across folds is a tie, and a tie goes to the model we can read. The comparison uses the detection measure of section 7.3, not R squared alone.

**Stage 2, score and decision.**

Score of one game: the predicted level of the player minus the predicted level of the lobby. For a real account the lobby is the other nine players of the same game, so the score needs no rank. For a planted account the lobby is the average prediction at the target level. Score of a window: the mean over its games.

| Decision rule | What it looks at | Where it can be measured |
| --- | --- | --- |
| D, dominance. The hand-written ban rule: lane lead and share of team gold after minute 15 both in the top quarter of the lobby, in most games of the window. | How the account did against its lobby | Real accounts only. A planted game keeps the dominance of its original lobby. |
| S, skill. A threshold on the score. | Fundamentals | Planted and real accounts |
| D and S together. The ban candidate: the account crushes the lobby and its fundamentals belong to a higher tier. | Both | Planted protocol B and real accounts |
| Learned rule. Logistic regression on S and D, and a shallow decision tree on the same two inputs. | Both, with learned weights | Real accounts, grouped by account |

Logistic regression gives a probability, so the two action thresholds are explicit and the precision and recall tradeoff can be read from one curve. The shallow tree learns a rule that we can set beside the hand-written one.

**Why regression first and not one classifier.** The skill model is trained on rank only. It never sees a smurf label, planted or real. Every smurf test is then out of sample for it, and it cannot learn an artifact of how we planted the positives. The learned rule has only two inputs, so the noisy real labels cannot be overfitted by much.

**Left out on purpose.** Recommender methods and TF-IDF: no rating matrix and no text. Naive Bayes and clustering: possible, but they add no tradeoff that the ladder does not already show. They are the first additions if time allows.

## 6. Validation protocol

- Five folds, grouped by sampled player and balanced by tier. Every prediction in the report is out of fold.
- Settings are tuned by an inner grouped split on the training folds.
- Every model comparison shows the mean and the spread across folds.
- Intervals come from a bootstrap over accounts, not over games, because the games of one account are not independent.
- Fixed random seeds. One command reruns everything from the CSV tables.
- The main result is repeated on games from the last 60 days only, as the check on old games (A7).

## 7. Evaluation

**7.1 Skill model.** Error in levels (MAE) is the headline because it reads directly: "off by 1.6 tiers on one game". Also R squared and Spearman. All against the two baselines, by role and by level, with a plot of predicted against true level.

**7.2 Bias and variance, in three places.**
- *Model complexity.* Training and validation error against the penalty for ridge and lasso, and against depth for the tree.
- *Data size.* A learning curve: error against the number of training rows. It answers whether more than 20,000 rows would have helped.
- *Evidence per account.* Error of the n-game average against n. *Preliminary*: the rank correlation with the true level is 0.66 for one game, 0.78 for three, 0.82 for five and 0.83 for ten. Averaging removes game-to-game noise fast, then stops helping.

**7.3 Signal and noise: two numbers decide detection.**
- *Signal.* The mean prediction rises from 2.3 in Iron lobbies to 5.3 in Master+ lobbies, which is 0.42 predicted levels per true level. The model pulls everyone toward the middle. A planted player from k levels up moves the score by about 0.42 times k. For a calibrated model this slope equals R squared, so a better skill model raises the signal directly.
- *Noise.* Honest accounts are spread around zero. *Preliminary*: the spread (standard deviation) is 1.18 levels for one game and 0.58 for the mean of about 14 games. About 75 percent of the account-level spread is persistent. Some Bronze players have Gold-like numbers in every game, from style, role or champion.
- *Ratio.* With ten or more games, a gap of 2 levels is about 1.5 spreads and a gap of 4 levels is about 3 spreads. The first is visible but gives many false alarms. The second is clear.
- *Ceiling.* More games shrink only the noise part. The persistent part, about 0.5 levels, stays. So a gap of 2 levels tops out near 1.7 spreads however many games we see. A better model or a fairer comparison, for example per champion, can raise that ceiling. More games cannot.

The final analysis checks this two-number model against the measured grid below, and it ranks the stage 1 models by signal over noise.

**7.4 Detection.** ROC and precision-recall curves for planted smurfs, by gap and by window length. A grid of recall at a 1 percent false positive rate over gap and games. Confusion matrices at the two action thresholds. *Preliminary*, protocol A, with thresholds not yet held out (rule L9):

| Gap in levels | AUC, 1 game | AUC, 10 games | Recall at 1% false positives, 10 games |
| --- | --- | --- | --- |
| 1 | 0.60 | 0.68 | not measured |
| 2 | 0.68 | 0.81 | 0.32 |
| 3 | 0.75 | 0.90 | 0.43 |
| 4 | 0.82 | 0.96 | 0.54 |
| 5 | 0.87 | 0.99 | 0.85 |

AUC is the chance that a random planted account scores above a random native. This is the shape of the answer: a one-tier smurf is not detectable, and a Diamond-level player in Silver or below is, with enough games.

**7.5 Precision needs a base rate.** Recall and the false positive rate do not depend on how common smurfs are. Precision does. With recall 0.54 and 1 percent false positives, precision is 35 percent if 1 in 100 accounts is a smurf, 52 percent at 2 in 100, and 74 percent at 5 in 100. The report gives precision at several assumed rates and says that the true rate is unknown. The share of out-of-place accounts in our own lookups gives one measured reference point. The conclusion for the ban decision: a 1 percent false positive rate is good enough for a flag and not for a ban. A ban needs a stricter threshold or a second kind of evidence, such as dominance (rule D) or the climb.

**7.6 Real-account checks.** Rank inside the lobby: the correlation between the score and the player's rank relative to the lobby, inside each game. Out-of-place accounts: precision and recall of rules D, S, D and S, and the learned rule, with Wilson intervals, for the three context rows. Known smurfs: flagged or not, and after how many games.

**7.7 Error analysis.** Read the strongest false positives and false negatives one by one. *Preliminary*: the native furthest above its lobby is a Bronze bot laner with three champions in 13 games and an old account, which fits a one-trick player who farms well. Expected false negatives: smurfs who play support or who do not try. Detection is reported by role and by target level.

**7.8 Bias and limitations.** Role bias if supports are caught less often. Champion bias. Region and patch. Label noise at every source. The planted lower bound. Few accounts per tier. Each item points to its entry in `assumptions.md`.

## 8. What goes in the report

Core set, in order: the model comparison table, the tree depth curve, predicted against true level, error against number of games, the signal-and-noise summary, the detection grid, the confusion matrices with the base-rate table, the real-account table, the coefficients of the chosen model, and the error analysis table.

Cut order if space or time runs short: the learning curve, the known-smurf case studies, the follow-up windows (the real-account checks then use one game per account), the neural network.
