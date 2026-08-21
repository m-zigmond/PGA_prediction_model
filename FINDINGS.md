# What I Found — Predicting the BMW Championship

**Dataset:** 36,864 player-tournament rows, PGA Tour 2014-2022 (Kaggle), plus a course-characteristics table I built by hand
**Tools:** R — dplyr/readr/lubridate/zoo for cleaning, caret/xgboost/pROC for modeling, ggplot2 for the charts
**Target tournament:** 2026 BMW Championship, Bellerive Country Club, St. Louis — played Aug 20-23, 2026

---

## The idea

I wanted to try predicting golf, but not just "who's good" — I wanted to test something more specific: does it matter whether a player's game actually *fits* the course they're playing? Some players are long and can overpower a course; some are shorter but more accurate and rely on precision instead. Most public golf models I'd seen just look at overall form. I wanted to build a stat that captures course-fit specifically, and see if it actually adds anything.

Bellerive Country Club was the perfect test case because it hasn't hosted a regular tournament since 2018 (or at least, that's what I thought going in — more on that later). It's long (7,448 yards), hard, and only has 2 par-5s, which is a specific and kind of brutal profile. So the real question was: can I teach a model "here's how this specific player tends to do on courses shaped like Bellerive," using nothing but their history on *other* long/tough courses, and does that help predict how they'll do here?

---

## Building the baseline

Before any of the fancy stuff, I built two basic models predicting **made the cut, yes or no**, using each player's recent form (last 6 tournaments) plus their course-fit stat:

| Model | Test accuracy | Notes |
|---|---:|---|
| Logistic regression | 59.7% | All features statistically significant, signs made golf sense |
| XGBoost (untuned) | 58.9% | Basically tied with logistic regression |

Honest first finding: XGBoost, the "fancier" model, didn't beat plain logistic regression here. I was a little disappointed by this at first, ngl, but the more I sat with it, the more I liked it as a finding — it means the value in this project is in the features I engineered, not in throwing a more complicated algorithm at the problem. Complex isn't automatically better, and I'd rather report that honestly than pretend XGBoost won because it's supposed to.

One thing that *did* hold up in both models: my custom course-fit feature landed 6th out of 9 features by importance in the untuned XGBoost model — not the top feature, but a real, meaningful contribution, not just filler.

---

## Threshold tuning and cross-validation (small, honest wins)

Two quick improvements before the bigger stuff:

**Threshold tuning** — by default, models call anything over 50% probability a "yes." Using the `pROC` package to find a better cutoff (0.564 instead of 0.5) didn't move accuracy, but it fixed something accuracy was hiding: sensitivity (catching the players who *do* make the cut) jumped from 0.30 to 0.56. Accuracy alone was masking a model that was bad at predicting one whole side of the outcome.

**Time-based cross-validation** — instead of one lucky/unlucky train-test split, I trained on all seasons before year X and tested on year X, for X = 2018 through 2022. Mean AUC across all 5 folds: 0.632. Performance held up consistently except for 2021, which came in noticeably lower — my best guess is COVID-disrupted scheduling that season, though I didn't dig deeper into that specific year.

---

## Tuning the model (a small win, and an honest one)

I ran a random search over XGBoost's hyperparameters — 20 different combinations of tree depth, learning rate, and a few others — but I made sure to only tune against cross-validation, never touching the actual holdout test set until the very end, so I couldn't accidentally cheat my way to a better number.

![Chart showing AUC barely moving across tuning stages, then jumping when the target variable changed](/images/01_project_journey.png)

Tuning nudged AUC from 0.611 to 0.615 — a real improvement, just a small one. That gap between "the model I built" and "the target I picked" (the huge jump on the right of that chart) is basically the whole plot twist of this project, which I'll get to.

---

## Two things I tried that didn't work (and I'm including them anyway)

I tested two feature ideas I was genuinely confident about going in. Both failed, and I think that's worth showing instead of only reporting the stuff that worked.

**Idea 1: recent tournaments should count more than older ones.** Right now "recent form" is a flat average of the last 6 tournaments — a great round from last week counts exactly the same as one from 5 tournaments ago. I built a version that weights recent results more heavily (exponential decay), tested it, and it made AUC slightly *worse* (0.6154 → 0.6139). To make sure I wasn't just testing the wrong decay rate, I re-ran it with 7 different decay speeds. Same story every time — none of them beat the plain average. Apparently, within a 6-tournament window, "recent" and "a month or two ago" carry about the same signal.

**Idea 2: does consistency matter, separately from average form?** I added a feature measuring how volatile a player's scoring has been (standard deviation over the trailing window), thinking a streaky player might behave differently than a steady one even with the same average. It also made things slightly worse (0.6145 → 0.6132). Dropped it.

Neither of these is a huge deal on its own, but I think showing "I tested this and it didn't pan out" is more honest than only reporting the ideas that worked.

---

## The part where I almost reported the wrong thing (data quality)

While rebuilding the pipeline, R threw a warning about a "many-to-many" join that shouldn't happen with clean data. I dug in and found 21 rows in the raw Kaggle file where the same player, same tournament, same date appeared **twice**, with two different stroke-gained numbers. Not a real doubleheader (nobody plays two tournaments the same day) — almost certainly a scraping/merge glitch in the original dataset. Kaggle's own "0% missing/mismatched values" quality badge wouldn't have caught this, because nothing was missing, it was just quietly duplicated.

Left alone, this would've given those 21 player-tournaments double weight during training. I fixed it by de-duplicating right when the raw data loads (36,864 rows → 36,843). Small fix, but I almost didn't notice it, and I think catching a silent duplication bug that a basic quality check wouldn't flag is a better data-hygiene story than anything else in this project.

---

## The big one: extending the course data broke my assumption about the whole project

At this point I only had characteristics (par, yardage, difficulty) built for the top 25 most-played courses in the dataset — 67 courses were unmatched. I filled in those 67 from general golf knowledge (**flagged as unverified in `course_characteristics.csv` — I did not double check these against an official source, so if anything about a specific course looks off, that's why**).

On its own, adding those 67 courses barely helped accuracy — I made sure to check this fairly, by testing the *exact same* rows before and after, and the real effect was basically zero (+0.0005 AUC). A first, sloppier before-and-after comparison made it look like a huge win (0.615 → 0.640), but that was almost entirely because more rows became usable, not because the course data itself was better. Glad I checked before reporting that as a real finding.

But filling in those 67 courses is what led to the actual big discovery. A handful of the newly-added courses turned out to be **real past BMW Championships that were sitting in the data unused** — 2015 (Conway Farms), 2016 (Crooked Stick), 2017 (Conway Farms again), 2018 (Aronimink), 2019 (Medinah), 2020 (Olympia Fields), and 2021 (Caves Valley). 481 total rows, right there, from the actual tournament I was trying to predict.

So I checked something: across every single one of those 481 rows, how many players "made the cut"?

**100%. Every single row, every single year.**

That's not a data error — it's a golf fact I hadn't accounted for. The BMW Championship is a FedEx Cup Playoff event with a fixed field of about 70 invited players and **no 36-hole cut**. Everyone who's invited plays all four rounds, guaranteed. There's nothing to "miss."

Which means my whole model, as built, could never have actually answered the question this project exists to answer. Predicting "will this player make the cut at the BMW Championship" is like predicting whether Tuesday follows Monday — the model doesn't need to be smarter, the question itself doesn't have a real answer at this specific tournament.

---

## Fixing it: switching the target to top-10 finish

I re-built everything around predicting **top-10 finish** instead of made-cut — a real, varying outcome even at a no-cut event (78 top-10s out of 481 BMW rows historically, so plenty of signal). On the normal test set, this alone was a bigger jump than anything else I'd tried:

| Target | AUC | Balanced Accuracy |
|---|---:|---:|
| made_cut (best version) | 0.615-0.640 | 0.584-0.606 |
| **top10** | **0.696-0.698** | **0.642-0.644** |

Then I ran the real test: backtesting against all 7 actual BMW Championships, training each year only on data from *before* that tournament, so nothing "sees the future."

![Bar chart of AUC by year for the 7 real BMW Championship backtests, 2020 highlighted as an outlier](images/03_bmw_backtest.png)

Mean AUC across all 7 real editions: **0.70**. 2020 stands out as the weak year (0.52, barely better than a coin flip) — I'd guess that's tied to the COVID-disrupted 2020 season, which lines up with 2021 being an odd year out earlier in this project's general cross-validation too, though I didn't chase that connection further than noting it. Every other year from 2017 on is solidly above 0.75.

Here's what actually ended up mattering most to the final model:

![Feature importance chart for the final top-10 model](images/02_feature_importance.png)

Made-cut rate and top-10 rate (basically, "has this player been playing well lately") dominate, which makes sense. But the course-fit feature I built from scratch — how a player has historically performed specifically on long, tough courses — lands 3rd, ahead of every raw stroke-gained stat except recent driving. That's the part of this project I'm proudest of: it's not a stat that came with the dataset, it's something I had to design and build myself, and it earned its spot.

---

## Scoring the actual 2026 field

Once I had a model I trusted, I wanted to see it do the thing it was built for: score the real players in the real 2026 BMW Championship. The problem is my training data stops in mid-2022, and the tournament is happening literally this week — there's a multi-year gap between "the data I have" and "right now."

So I pulled the real field (all 50 players, official FedEx Cup standings) live, and got real current-season stroke-gained stats for most of the field from PGA Tour's own stats site. A few honest gaps in this part, laid out plainly instead of hidden:

- **Made-cut rate and top-10 rate this season — the model's two most important inputs — aren't measured here**, because a "cuts made / top-10s" stat category wasn't available from the source I was pulling from. I substituted each player's FedEx Cup standing as a stand-in (it's built from cuts/top-10s/wins, so it's a reasonable proxy, just not the same as measuring it directly).
- I only collected current SG:Off-the-tee and SG:Approach data (the two most important shot-quality stats) — skipped around-the-green and putting to save time, since those ranked lowest in every importance test earlier in the project.
- 17 of the 50 players are recent enough Tour arrivals that they have zero history in the 2014-2022 dataset, so they're scored on current form alone, no course-fit signal.

With all that on the table, here's what the model actually said:

![Bar chart of the model's top 15 picks for the 2026 BMW Championship](images/04_2026_field_predictions.png)

Scottie Scheffler comes out clearly on top (46.5% predicted chance of a top-10 finish), which isn't exactly a bold call given how dominant his season's been, but it's a good sanity check that the model isn't producing nonsense. Cameron Young, Rory McIlroy, and Collin Morikawa round out the top 4.

---

## Three more things I tested (interactions, regularization, ensembling)

Once the top-10 model was working, I circled back and tested the remaining ideas on my list — this time against the target that actually matters.

**Interaction features.** Golf logic says driving distance should matter *more* specifically on long courses, not just matter in general everywhere. I built that as an explicit interaction term (driving stat × course length, approach stat × difficulty) so the model could see it directly. It made things very slightly worse (0.6964 → 0.6955). Another idea that sounded right and didn't hold up under testing.

**Regularized logistic regression (LASSO).** I ran `glmnet` to see if shrinking or dropping weak features would help. The LASSO barely regularized anything — the best-performing penalty was so small it kept every single feature, and the result (0.7020 AUC) was nearly identical to a plain, unregularized `glm` (0.7022). Not really a discovery on its own, but a useful confirmation: none of the 9 features I built are dead weight that a stricter model wants to throw out.

**Ensembling glm + XGBoost.** Averaging the two models' predictions came in at 0.7008 — worse than glm alone. Ensembling only helps when the two models are making *different* kinds of mistakes; here, they were similar enough that averaging just diluted the better one.

![Bar chart comparing final model AUC across XGBoost, interactions, glm, LASSO, and ensemble](images/05_final_model_comparison.png)

The real finding buried in all three of these tests: **plain logistic regression (0.7022 AUC) quietly beat every version of XGBoost I built** for the top-10 target, same as it basically tied XGBoost back on the made-cut target at the very start of this project. That's twice now that the "simpler" model held its own against the "fancier" one. I don't think that means XGBoost is bad — it just means, for a dataset and feature set this size, a well-built linear model is a completely legitimate answer, not a fallback.

---

## Re-scoring the field with the model that actually won

Since plain logistic regression beat XGBoost in the model comparison above, I went back and scored the real 2026 field a second time with `glm` instead, using the exact same inputs (real current-season stats, real course-fit history, FedEx-standing proxy for the two missing rate features).

![Scatter plot comparing glm and XGBoost predicted probabilities for the 2026 field, most points near the diagonal](images/06_glm_vs_xgboost.png)

The two models agree almost completely on the overall shape of the field — a 0.97 rank correlation across all 50 players, and the same six names (Scheffler, Cameron Young, McIlroy, Morikawa, Schauffele, Fleetwood) occupy the top 6 spots either way. But they don't agree on **who's #1**: XGBoost has Scottie Scheffler clearly on top (46.5%), while glm actually puts **Cameron Young** first (32.9%) with Scheffler 2nd (29.9%). Neither model is "wrong" here — they're reading the same inputs slightly differently, and honestly I don't think there's a clean way to say which one's right without waiting to see what actually happens this week. I'm including both versions (`bmw_2026_predictions.csv` for XGBoost, `bmw_2026_predictions_glm.csv` for glm) rather than picking one and pretending the other didn't exist.

---

## What I'd tell someone about this project

If I only had one sentence: **the target variable mattered more than every other decision I made combined** — no amount of feature engineering or tuning would have fixed a model built to predict an outcome that doesn't exist at the actual tournament.

Beyond that, the course-fit feature genuinely holds up — it's a real, meaningful signal, not just a nice idea that fell apart under testing, which is what I was most worried about walking in. And I'd rather hand someone a project with two negative results and one caught mistake in it than one that suspiciously never went wrong anywhere.

If I kept going on this, the thing I'd want to fix most is finding a real source for current-season cuts-made/top-10 stats instead of approximating them from FedEx Cup standing — that's the one input in the final scoring step I'm least confident in.
