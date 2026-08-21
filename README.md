BMW Championship Prediction Model (R)

This is my sixth portfolio project, and easily the biggest one so far. I wanted to try something past SQL/Excel/Tableau — actual machine learning, in R, on real PGA Tour data — and see if I could build something that predicts golf results instead of just describing them.

The goal, in one sentence: predict who's likely to finish well at the 2026 BMW Championship at Bellerive Country Club, using historical PGA Tour stats and a "course-fit" idea I built myself — does a player's game (long and powerful vs. short and accurate) actually match what a specific course demands.

The dataset

"PGA Tour Golf Data 2015-2022" from Kaggle — 36,864 rows, one row per player per tournament, with stroke-gained stats (off-the-tee, approach, around-the-green, putting), finish position, made-cut, and purse. I also hand-built a second table (`course_characteristics.csv`) with par/yardage/difficulty for every course that shows up in the data, since that's not something the Kaggle dataset comes with.

What I was trying to figure out

Bellerive hasn't hosted a regular tournament since 2018, so it's not something you can just look up a "who's good there" stat for. It's long (7,448 yards), tough, and short on par-5s — basically a course that rewards players who hit it far and can survive brutal length, not the shorter/more precise player. So the actual question became: can I build a stat that captures "how does this player do on courses shaped like Bellerive," and does adding that to a normal prediction model actually help?

What I found

Tuning the model helped a little, but not nearly as much as I expected — most of the gains came from better data, not better math (see chart 1)
Two feature ideas I was pretty confident about (weighting recent tournaments more, adding a "how streaky is this player" stat) just... didn't help. Tested both properly, both made things slightly worse.
The biggest thing I found wasn't a stat at all — it was realizing my original target variable (predicting whether someone makes the cut) is literally meaningless for the actual tournament I was trying to predict, because the BMW Championship doesn't have a cut. Full story on that is in FINDINGS.md, it's the part I'm most proud of catching.
After fixing that, I backtested the model against all 7 real BMW Championships sitting in the data (2015-2021) and it actually holds up — averaging 0.70 AUC, which is solidly better than a coin flip at picking out who finishes top-10.
Circled back and tested interaction features, a regularized (LASSO) version of logistic regression, and an ensemble of glm + XGBoost. None of them beat plain logistic regression, which quietly turned out to be the best single model in the whole project — twice.
Scored the actual real 2026 field with both XGBoost and glm. They agree on almost everyone (0.97 rank correlation) but disagree on who's actually #1 — XGBoost says Scottie Scheffler, glm says Cameron Young.

Full write-up, including the mistakes and the part where I almost didn't catch the biggest issue, is in FINDINGS.md.

A note on how this was made

I did all the thinking on what to test and why (the golf logic, what features made sense, what I actually wanted to know), but I leaned on AI (Claude) heavily for the R and statistics side of this — writing/debugging the actual modeling code, and honestly, explaining to me what stuff like AUC, Kappa, and cross-validation output actually meant in plain terms. This is my first project that goes past basic descriptive stats into real model evaluation, and I wanted to be upfront that I didn't already know how to read a confusion matrix walking in. I made sure I understood every result before writing it down here, but I'm not going to pretend I derived the statistics myself.

Files in this repo

bmw_predict_cleaning.R — loads the raw data, joins course info, builds all the rolling-average and course-fit features (with a running commentary on a duplicate-row bug I found and fixed along the way)
bmw_predict.R — the actual modeling: logistic regression baseline, XGBoost, hyperparameter tuning, and every improvement I tried, in order, including the ones that didn't work
score_2026_field.R — scores the real 2026 field using current-season stats (XGBoost)
score_2026_field_glm.R — same thing, but with the glm model that ended up winning
field_2026.csv / current_sg_stats_2026.csv — the real field and real current-season stats I pulled together for the actual prediction
course_characteristics.csv — par/yardage/difficulty for every course in the dataset (67 of the 92 courses were researched from general golf knowledge, not an official source — flagged as such in the file)
charts/ — the visuals referenced in FINDINGS.md
FINDINGS.md — the full write-up

Tools

R (dplyr, readr, lubridate, zoo for the data pipeline; caret, xgboost, pROC for the modeling; ggplot2 for the charts). Also used live web search to pull the actual 2026 field and FedEx Cup standings, and PGA Tour's official stats site (via screenshots) for real current-season player stats.
