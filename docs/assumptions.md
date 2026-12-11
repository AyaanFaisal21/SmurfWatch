# Assumptions and simplifications

This file is the running record of every place where the project was cut down or where an assumption replaced something we could not observe. Each entry says what we did, why, what the full version would need, and how it can move the results. The final report takes its limitations section from here. Add an entry when a new shortcut is made.

Last updated: 2026-12-10.

## Definition and scope

**A1. A smurf is defined by skill, not by identity.**
We call an account a smurf when its player performs like players several tiers above the lobby, across several games. We cannot see who is behind an account. An alternate account of a strong player, a borrowed or bought account, a boosting service, and a talented real newcomer all look the same to us.
Full version: identity evidence that only Riot has, such as devices, payment data and linked accounts.
Effect: the detector finds accounts that are too strong for the lobby. It cannot say why. This limits what action is fair. See A2.

**A2. The decision is framed as two actions with different costs.**
A flag for faster rank placement is cheap to get wrong. A ban is expensive to get wrong. We set one threshold for each. We do not claim the project can justify a ban by itself.
Full version: a human review step and identity evidence before a ban.

**A3. The borrowed-account case is out of scope.**
An established account that suddenly plays far above its own history needs a comparison with that account's past. We compare each account with its lobby, not with its own earlier games. We hold at most 14 games per sampled player.
Full version: a long match history per account and a change-point test.

**A4. Duo queue is not observed.**
Premade pairs can pull a strong player into a weaker lobby. The API does not mark premades in match data.
Effect: some lobbies are wider in skill than the sampled player's tier suggests.

## Sampling

**A5. One region, equal allocation, recent games only.**
North America only. 15 sampled players per tier from three ladder pages per division, with their 14 most recent ranked solo games. Collection stopped at 20,000 participant rows to fit the time available on a development API key.
Effect: the tier mix is flat, but the real ladder is bell-shaped. Rates measured here, such as the share of new accounts, are not ladder-wide rates. Apex tiers are oversampled.

**A6. Account-level results rest on few accounts.**
Only the 150 sampled players have many games each. Other accounts mostly appear once. Results for windows of several games use about 15 accounts per tier.
Effect: wide intervals on every account-level number. We report the intervals.

**A7. Old games are kept.**
Sampled players who play rarely bring in games up to about 520 days old. About 40 percent of matches are more than 60 days old, and the share is higher in low tiers. We checked for drift: for Gold to Emerald non-support rows, CS per minute is 6.85 in recent games and 6.94 in older games, and gold at minute 10 is 3,666 against 3,668.
Decision: keep all games for the skill model and repeat the main result on recent games only as a sensitivity check.

## Skill reference and labels

**A8. The lobby's skill is the sampled player's current tier.**
Hidden matchmaking rating is not available. Matchmaking keeps a lobby in a narrow band, so the sampled player's tier stands in for all ten players.
Effect: label noise of about one tier. Rank lookups for recent matches let us measure the real spread inside a lobby and report it. For the real-account checks the lobby's level is the median current rank of its ten players.

**A9. Master, Grandmaster and Challenger are one level.**
The three apex tiers share one ladder and the same lobbies. In our data, 72 to 80 percent of Grandmaster and Challenger rows belong to accounts that appear under more than one sampled player.
Decision: merge them into one level, Master+, for modeling. The scale has eight levels.

**A10. A rank is the rank on the lookup day, not on the game day.**
The sampled player's tier is from the sampling day. The rank lookups are from 2026-12-10 and 2026-12-11.
Effect: for old games the label can be stale. The climber label uses only matches from the last 60 days.

**A11. Account age is the summoner level.**
The API gives no creation date. Ranked play needs level 30. We call an account new below level 50 and report sensitivity at 40, 75 and 100.
Effect: bought level-30 accounts and bot-leveled accounts look new. Old accounts with little play also look new. A new account is not the same as a smurf: in Iron, new accounts perform below their lobby.

**A12. No ground truth for smurfs exists in public data.**
We use three partial sources. Each has a known flaw.
- Planted smurfs: real games of higher-tier players scored as if they were played in a lower lobby. Assumption: a strong player's own stats are at least as good against weaker opponents. The real gap is probably larger, so recall is a lower bound. A planted game keeps the context of its original lobby, so it cannot show how the player would dominate the weaker lobby.
- Out-of-place accounts: accounts in recent matches whose current rank is two or more tiers above the lobby's median. We have no rank history. The account either climbed after the game or was above the lobby on the game day, for example in a duo. Real improvement, placement after a reset, and decayed accounts that climb back are mixed in.
- Known smurfs: a few publicly documented climb accounts as case studies. Too few for a rate.

**A13. Climber context comes from one lookup per account.**
We read season wins, losses and the hot-streak, fresh-blood, veteran and inactive flags from the league entry. We do not pull each account's match history to see wins and losses over time.
Full version: about 30 or more API calls per account for a game-by-game history.
Effect: we separate a smurf-like climber (new account, few season games, high win rate) from a regular climber (old account, many games) with season totals only. Accounts between the two groups are reported as ambiguous, not forced into a class.

## Features

**A14. Performance is normalized by role only, not by champion.**
A champion's kit changes CS, damage and vision numbers. We do not model that, and champion identity is not a model feature because it follows the meta and is easy to game.
Effect: farming champions and one-trick players are a likely source of false positives. The error analysis checks this.

**A15. Decision quality is two proxies.**
Downtime farming: CS and gold per minute during minutes 2 to 20 with no kill, death, assist or objective. Objective presence: share of takes where the player was the killer, an assist, or within 2,500 map units at the nearest one-minute frame. There is no model of game state, and we do not judge whether grouping or split-pushing was the better call.
Effect: presence is approximate because position frames come once per minute.

**A16. Fixed-minute snapshots describe only games that reached that minute.**
Later minutes describe longer games. Games under 15 minutes are left out of modeling because the minute 10, 14 and 15 features do not exist for them.

**A17. Roles come from Riot's position label.**
We do not validate it against position frames. Rows with no role are dropped, and a match is dropped if it no longer has ten rows.

**A18. The performance index in the exploratory analysis is a description, not a model.**
It is the equal-weight mean of z-scores inside lobby tier and role.

## Reproducibility

**A19. Player identifiers are tied to the developer application behind the API key.**
Riot encrypts PUUIDs per application. A key from another developer account cannot reuse the cached identifiers. The raw cache is about 1.3 GB, contains PUUIDs, and is not shipped. The shipped tables hold salted hashes.
Effect: graders can rerun every analysis from the CSV tables. They cannot extend the sample without a new collection.

## Modeling

**A20. Skill and lobby are the same number for every native player.**
The skill model learns what players of each level do in lobbies of that level. No native data shows a Diamond player in a Gold lobby, so the model cannot fully separate a strong player from a high-level game.
Full version: games with a known off-level player, which only Riot can label.
What we do: use only the player's own statistics, report detection with and without the statistics that depend on the team, and test the score inside single games where all ten players share the context.

**A21. Levels are treated as equally spaced.**
The regression target is 0 to 7. The step from Iron to Bronze counts the same as the step from Diamond to Master+. Real skill steps are not equal, and Master+ covers three tiers.
Effect: errors in levels are not comparable across the scale. Results are reported by level.

**A22. The planted test moves a stat line, not a player.**
A planted smurf is a real player of a higher level whose games are scored against a lobby of a lower level. The statistics stay as the player produced them against opponents of the player's own level. A real smurf plays against weaker opponents, picks champions for that purpose, and can play with friends.
Effect: the detection numbers are a simulation. Against weaker opponents the statistics would probably be better, so recall is probably a lower bound in that respect. The report says so in Sections 5.2 and 5.7.

**A23. A window is a random draw from the games of an account.**
The 10 games of a window are drawn at random from the 13 or 14 games of a sampled player, 20 draws per account. They are not consecutive games.
Effect: streaks and learning inside a window are not modeled.

**A24. The honest group is every sampled player.**
No sampled player has a label. The group can contain real smurfs.
Effect: the thresholds are stricter than necessary, and some "false alarms" can be correct flags.

**A25. The thresholds come from accounts of the training folds.**
The review flag is the 95th percentile and the strict flag is the 99th percentile of window scores of honest training accounts. With about 113 training accounts, one or two accounts set the strict threshold.
Effect: the realized false positive rates on held-out accounts are 5.6% and 1.5%, and the strict numbers have wide intervals.

**A26. The native expectation is a line fitted on level averages.**
A line fitted on single games left a tilt in the honest score (-0.19 in Iron, +0.10 in Master+), because the lobby reference is noisy. The final line is fitted on the mean of each level.
Effect: the mean honest score is 0.00 at every level.

**A27. The scoring model was chosen on the held-out predictions that also give the final numbers.**
Ridge, gradient boosting and the neural network were compared on the same folds, and gradient boosting was chosen for scoring.
Effect: a small optimism. The report shows ridge next to boosting, and the paired bootstrap interval for the difference.

**A28. Gradient boosting runs with early stopping off.**
The default early stopping of scikit-learn uses a random split inside the training data, which breaks the grouping by sampled player. The model uses 200 trees, and depth and learning rate are tuned on grouped inner folds.

**A29. The check against real ranks uses partial lookups.**
`ranks.csv` in the submission has 2,853 lookups out of about 8,100 planned. The rank of a lobby is estimated in two ways: the rank of the one sampled player, and the median rank of at least three other players of the match whose rank is known. An account is out of place when its rank is 2 tiers or more above that estimate.
Effect: 25 and 13 out-of-place accounts. The result is a hint, not a finding. The two estimates disagree, which shows that the tier of one player is a noisy label for a lobby.

**A30. Library versions change the last digits.**
The report numbers come from pandas 2.3.1, NumPy 2.3.1, SciPy 1.16.2, scikit-learn 1.7.2 and Matplotlib 3.10.6. With scikit-learn 1.10.0 the error of the skill model changes by 0.005 levels or less, AUC by 0.001, and the recall of the strict flag by up to 0.05.
