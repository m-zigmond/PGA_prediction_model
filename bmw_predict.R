library(dplyr)
library(readr)

df <- read_csv("pga_training_table.csv", show_col_types = FALSE)

library(caret)   # for confusionMatrix and helper functions

# ------------------------------------------------------------
# Drop rows with no target or no rolling features yet
# (early-career rows for each player, and any missing course match)
# ------------------------------------------------------------
model_df <- df %>%
  filter(!is.na(made_cut), !is.na(sg_total_recent), !is.na(length_bucket)) %>%
  mutate(length_bucket = factor(length_bucket, levels = c("short","medium","long")),
         difficulty_tier = factor(difficulty_tier, levels = c("easy","medium","hard")))

# ------------------------------------------------------------
# Split by date: train on everything before 2021, test on 2021-2022
# ------------------------------------------------------------
train_df <- model_df %>% filter(date < as.Date("2021-01-01"))
test_df  <- model_df %>% filter(date >= as.Date("2021-01-01"))

cat("Train rows:", nrow(train_df), " Test rows:", nrow(test_df), "\n")

# ------------------------------------------------------------
# Baseline model: logistic regression predicting made_cut
# ------------------------------------------------------------
baseline_model <- glm(
  made_cut ~ sg_ott_recent + sg_app_recent + sg_arg_recent + sg_putt_recent +
    made_cut_rate + top10_rate + length_bucket + difficulty_tier +
    sg_ott_long_running,
  data = train_df,
  family = "binomial"
)

summary(baseline_model)

# ------------------------------------------------------------
# Evaluate on test set
# ------------------------------------------------------------
test_df$pred_prob <- predict(baseline_model, newdata = test_df, type = "response")
test_df$pred_class <- ifelse(test_df$pred_prob > 0.5, 1, 0)

confusionMatrix(factor(test_df$pred_class), factor(test_df$made_cut))

# ==============================================================
# MODEL 2: XGBoost
# ==============================================================
library(xgboost)
library(Matrix)

# ------------------------------------------------------------
# Build feature matrix
# XGBoost needs numeric input only, so factors get converted
# to dummy (one-hot) columns via model.matrix.
# We reuse train_df / test_df / model_df from the glm step above.
# ------------------------------------------------------------

feature_formula <- ~ sg_ott_recent + sg_app_recent + sg_arg_recent + sg_putt_recent +
  made_cut_rate + top10_rate + length_bucket + difficulty_tier +
  sg_ott_long_running - 1   # -1 drops the intercept column

# model.matrix drops rows with NA by default, same issue as glm.
# To let XGBoost actually use those rows, we temporarily replace
# NA with a sentinel value it can learn to treat specially.
# (XGBoost's *native* missing handling works best with true NAs
# passed through xgb.DMatrix "missing" argument, so we do that
# instead of using model.matrix's NA-dropping behavior.)

prep_matrix <- function(data) {
  data %>%
    mutate(
      length_bucket = as.numeric(length_bucket),     # short=1, medium=2, long=3
      difficulty_tier = as.numeric(difficulty_tier)  # easy=1, medium=2, hard=3
    ) %>%
    select(sg_ott_recent, sg_app_recent, sg_arg_recent, sg_putt_recent,
           made_cut_rate, top10_rate, length_bucket, difficulty_tier,
           sg_ott_long_running) %>%
    as.matrix()
}

train_matrix <- prep_matrix(train_df)
test_matrix  <- prep_matrix(test_df)

train_label <- train_df$made_cut
test_label  <- test_df$made_cut

# Build DMatrix objects, explicitly telling XGBoost that NA means
# "missing" so it uses its native handling instead of erroring out
dtrain <- xgb.DMatrix(data = train_matrix, label = train_label, missing = NA)
dtest  <- xgb.DMatrix(data = test_matrix,  label = test_label,  missing = NA)

# ------------------------------------------------------------
# Train XGBoost
# ------------------------------------------------------------
xgb_model <- xgboost(
  data = dtrain,
  objective = "binary:logistic",
  eval_metric = "logloss",
  nrounds = 100,
  max_depth = 4,
  eta = 0.1,
  verbose = 0
)

# ------------------------------------------------------------
# Evaluate on test set
# ------------------------------------------------------------
xgb_pred_prob <- predict(xgb_model, dtest)
xgb_pred_class <- ifelse(xgb_pred_prob > 0.5, 1, 0)

confusionMatrix(factor(xgb_pred_class), factor(test_label))

# ------------------------------------------------------------
# Feature importance - which features actually mattered
# ------------------------------------------------------------
importance_matrix <- xgb.importance(model = xgb_model)
print(importance_matrix)
xgb.plot.importance(importance_matrix)

# ==============================================================
# IMPROVEMENT 1: Find a better classification threshold
# ==============================================================
library(pROC)

roc_obj <- roc(test_label, xgb_pred_prob)

# AUC tells us how good the model is at ranking/separating
# made-cut vs missed-cut, independent of any threshold choice
auc(roc_obj)

# Find the threshold that best balances sensitivity and specificity
best_threshold <- coords(roc_obj, "best", ret = "threshold")
print(best_threshold)

# Re-classify using the better threshold instead of the default 0.5
xgb_pred_class_v2 <- ifelse(xgb_pred_prob > best_threshold$threshold, 1, 0)

confusionMatrix(factor(xgb_pred_class_v2), factor(test_label))

# ==============================================================
# IMPROVEMENT 2: Time-based cross-validation
# ==============================================================
# Instead of one train/test split, we do several: train on all
# seasons before year X, test on year X, and repeat for several
# values of X. This gives a much more honest estimate of real
# performance than a single lucky/unlucky split.

seasons_to_test <- c(2018, 2019, 2020, 2021, 2022)

cv_results <- data.frame()

for (test_season in seasons_to_test) {
  
  cv_train <- model_df %>% filter(season < test_season)
  cv_test  <- model_df %>% filter(season == test_season)
  
  # Skip if either side is too small to be meaningful
  if (nrow(cv_train) < 500 || nrow(cv_test) < 100) next
  
  cv_train_matrix <- prep_matrix(cv_train)
  cv_test_matrix  <- prep_matrix(cv_test)
  
  cv_dtrain <- xgb.DMatrix(data = cv_train_matrix, label = cv_train$made_cut, missing = NA)
  cv_dtest  <- xgb.DMatrix(data = cv_test_matrix,  label = cv_test$made_cut,  missing = NA)
  
  cv_model <- xgboost(
    data = cv_dtrain,
    objective = "binary:logistic",
    eval_metric = "logloss",
    nrounds = 100,
    max_depth = 4,
    eta = 0.1,
    verbose = 0
  )
  
  cv_pred_prob <- predict(cv_model, cv_dtest)
  
  # Use the same threshold approach as before: find the best
  # threshold on THIS fold's own ROC curve
  cv_roc <- roc(cv_test$made_cut, cv_pred_prob, quiet = TRUE)
  cv_threshold <- coords(cv_roc, "best", ret = "threshold")$threshold
  cv_pred_class <- ifelse(cv_pred_prob > cv_threshold, 1, 0)
  
  cv_cm <- confusionMatrix(factor(cv_pred_class), factor(cv_test$made_cut))
  
  cv_results <- rbind(cv_results, data.frame(
    test_season = test_season,
    n_train = nrow(cv_train),
    n_test = nrow(cv_test),
    auc = as.numeric(auc(cv_roc)),
    accuracy = cv_cm$overall["Accuracy"],
    balanced_accuracy = cv_cm$byClass["Balanced Accuracy"],
    sensitivity = cv_cm$byClass["Sensitivity"],
    specificity = cv_cm$byClass["Specificity"]
  ))
}

print(cv_results)

cat("\n--- Average across all folds ---\n")
cat("Mean AUC:", mean(cv_results$auc), "\n")
cat("Mean Accuracy:", mean(cv_results$accuracy), "\n")
cat("Mean Balanced Accuracy:", mean(cv_results$balanced_accuracy), "\n")

# ==============================================================
# IMPROVEMENT 3: XGBoost hyperparameter tuning
# ==============================================================
# Random search over max_depth, eta, nrounds, min_child_weight,
# subsample. Tuned USING THE SAME 5-FOLD TIME-BASED CV AS
# IMPROVEMENT #2 (not the single 2021-2022 test set) so we never
# let the true holdout leak into model selection. Each candidate
# hyperparameter set is scored by its mean AUC across the 5 folds;
# the best set is then re-fit once on the original train/test split
# for a final, honest comparison against the untuned model.

set.seed(42)

# Random search grid: sample n_candidates combinations instead of
# every combination (full grid would be 4x4x3x3x3 = 432 fits x 5
# folds = way too slow for a laptop run)
param_grid <- expand.grid(
  max_depth = c(3, 4, 5, 6),
  eta = c(0.01, 0.05, 0.1, 0.2),
  nrounds = c(100, 200, 300),
  min_child_weight = c(1, 5, 10),
  subsample = c(0.7, 0.85, 1.0)
)

n_candidates <- 20
candidates <- param_grid[sample(nrow(param_grid), n_candidates), ]

tune_results <- data.frame()

for (i in seq_len(nrow(candidates))) {

  params <- candidates[i, ]
  fold_aucs <- c()

  for (test_season in seasons_to_test) {

    cv_train <- model_df %>% filter(season < test_season)
    cv_test  <- model_df %>% filter(season == test_season)

    if (nrow(cv_train) < 500 || nrow(cv_test) < 100) next

    cv_train_matrix <- prep_matrix(cv_train)
    cv_test_matrix  <- prep_matrix(cv_test)

    cv_dtrain <- xgb.DMatrix(data = cv_train_matrix, label = cv_train$made_cut, missing = NA)
    cv_dtest  <- xgb.DMatrix(data = cv_test_matrix,  label = cv_test$made_cut,  missing = NA)

    cv_model <- xgboost(
      data = cv_dtrain,
      objective = "binary:logistic",
      eval_metric = "logloss",
      nrounds = params$nrounds,
      max_depth = params$max_depth,
      eta = params$eta,
      min_child_weight = params$min_child_weight,
      subsample = params$subsample,
      verbose = 0
    )

    cv_pred_prob <- predict(cv_model, cv_dtest)
    fold_auc <- as.numeric(auc(roc(cv_test$made_cut, cv_pred_prob, quiet = TRUE)))
    fold_aucs <- c(fold_aucs, fold_auc)
  }

  tune_results <- rbind(tune_results, data.frame(
    max_depth = params$max_depth,
    eta = params$eta,
    nrounds = params$nrounds,
    min_child_weight = params$min_child_weight,
    subsample = params$subsample,
    mean_auc = mean(fold_aucs)
  ))

  cat("Candidate", i, "of", nrow(candidates), "- mean AUC:", round(mean(fold_aucs), 4), "\n")
}

tune_results <- tune_results %>% arrange(desc(mean_auc))
print(tune_results)

# Checkpoint immediately so a crash on the refit below doesn't lose
# the whole 20-candidate search again.
write_csv(tune_results, "tune_results_checkpoint.csv")

best_params <- tune_results[1, ]
cat("\n--- Best hyperparameters (by mean CV AUC) ---\n")
print(best_params)

# ------------------------------------------------------------
# Re-fit the best candidate on the ORIGINAL train/test split
# (train < 2021, test >= 2021) for a final, honest comparison
# against the untuned XGBoost model from earlier in this script.
# ------------------------------------------------------------
xgb_model_tuned <- xgboost(
  data = dtrain,
  objective = "binary:logistic",
  eval_metric = "logloss",
  nrounds = best_params$nrounds,
  max_depth = best_params$max_depth,
  eta = best_params$eta,
  min_child_weight = best_params$min_child_weight,
  subsample = best_params$subsample,
  verbose = 0
)

xgb_tuned_pred_prob <- predict(xgb_model_tuned, dtest)

tuned_roc <- roc(test_label, xgb_tuned_pred_prob, quiet = TRUE)
cat("Tuned model AUC on held-out test set:", as.numeric(auc(tuned_roc)), "\n")

tuned_threshold <- coords(tuned_roc, "best", ret = "threshold")$threshold
xgb_tuned_pred_class <- ifelse(xgb_tuned_pred_prob > tuned_threshold, 1, 0)

confusionMatrix(factor(xgb_tuned_pred_class), factor(test_label))

# ==============================================================
# IMPROVEMENT 4: Recency-weighted (EWMA) rolling stats
# ==============================================================
# Does a result from last week deserve more weight than one from
# 5 tournaments ago? sg_ott_ewm / sg_app_ewm / etc. (built in
# bmw_predict_cleaning.R Step 4b) apply exponential decay instead
# of the flat 6-tournament mean used by sg_ott_recent etc.
#
# NEGATIVE RESULT: at half-life=2 tournaments, AUC went slightly
# DOWN (0.6154 flat vs 0.6139 ewm) rather than up. A follow-up
# half-life sweep (1,2,3,4,6,8,12 - see improvement4_halflife_sweep.R)
# showed AUC is essentially flat from half-life 3 upward, peaking
# marginally near half-life=4 (0.6157) and converging toward the
# plain flat-mean number as half-life grows (a large half-life is
# just a flat mean in disguise). Conclusion: within a 6-tournament
# window, recent and older results carry about equally useful
# signal for made-cut prediction - recency-weighting isn't a lever
# worth pulling further here. Both the flat (_recent) and EWMA
# (_ewm) columns are kept in pga_training_table.csv, but the flat
# versions remain the ones used going forward since they're at
# least as good and simpler. Full comparison code: improvement4_ewm.R
# and improvement4_halflife_sweep.R in this project folder.

# ==============================================================
# IMPROVEMENT 5: Consistency/variance feature (sg_total_sd)
# ==============================================================
# Does volatility matter, separately from average form? sg_total_sd
# (std dev of sg_total over the trailing 6 tournaments, built in
# bmw_predict_cleaning.R Step 4c) was added as a 10th feature.
#
# NEGATIVE RESULT: AUC went slightly DOWN (0.6145 baseline vs 0.6132
# with sg_total_sd added, evaluated on the same row subset both
# times). Not pursued further. Full comparison: improvement5_consistency.R

# ==============================================================
# IMPROVEMENT 6: Extend course_characteristics.csv to all 92 courses
# ==============================================================
# Originally only the top 25 courses (by row count) had characteristics
# data; ~11,000 rows had NA length_bucket/difficulty_tier. Filled in
# the remaining 67 courses from general golf knowledge - see
# course_characteristics_additions.csv (FLAGGED UNVERIFIED, spot-check
# before using in any published writeup).
#
# NUANCED RESULT: a naive before/after comparison looked like a big
# win (AUC 0.615 -> 0.640), but that was almost entirely because the
# test set got bigger (more courses now match = more usable rows),
# not because the course-fit signal itself got better. An isolated
# test - same exact test rows, only the training data's course
# coverage differs - showed the true effect is ~0 (+0.0005 AUC).
# Extending coverage doesn't help predictions for courses the model
# already knew. Full comparison: improvement6_full_courses.R and
# improvement6_isolated_test.R.
#
# BUT: filling in those 67 courses is what surfaced the single most
# important finding of the whole project (see below), so it was
# worth doing regardless of the raw AUC number.

# ==============================================================
# *** KEY FINDING: made_cut is meaningless for the real target ***
# ==============================================================
# The 67 newly-covered courses included 7 real BMW Championships
# hiding in the data (2015 Conway Farms, 2016 Crooked Stick, 2017
# Conway Farms, 2018 Aronimink, 2019 Medinah, 2020 Olympia Fields,
# 2021 Caves Valley - `tournament name` contains "BMW"). Checking
# made_cut across all 481 of those rows: 100% = 1, EVERY edition,
# ZERO variation. This is not a data bug - the BMW Championship is
# a FedEx Cup Playoff event with a fixed ~70-player field and NO
# 36-hole cut. Everyone invited plays all 4 rounds. So "predict
# whether a player makes the cut at the BMW Championship" is a
# nonsensical question for the actual tournament this project exists
# to predict - there is no cut to make. This makes Improvement #8
# (a different target variable) a BLOCKING fix, not an optional
# accuracy experiment: the eventual "score the 2026 BMW field" step
# cannot use made_cut at all.

# ==============================================================
# IMPROVEMENT 8 (fast-tracked ahead of #7/#9/#10 because of the
# finding above): switch target from made_cut to top10
# ==============================================================
# top10 (and pos, finish position) both vary properly across the
# BMW rows and are safe targets. Same tuned hyperparameters and
# feature set as before, just swapping the label column.

top10_model_df <- df %>%
  filter(!is.na(made_cut), !is.na(length_bucket)) %>%
  mutate(length_bucket = factor(length_bucket, levels = c("short","medium","long")),
         difficulty_tier = factor(difficulty_tier, levels = c("easy","medium","hard"))) %>%
  filter(!is.na(top10), !is.na(sg_ott_recent))

train_top10 <- top10_model_df %>% filter(date < as.Date("2021-01-01"))
test_top10  <- top10_model_df %>% filter(date >= as.Date("2021-01-01"))

top10_feature_cols <- c("sg_ott_recent", "sg_app_recent", "sg_arg_recent", "sg_putt_recent",
                         "made_cut_rate", "top10_rate", "length_bucket", "difficulty_tier",
                         "sg_ott_long_running")

prep_top10 <- function(data) {
  data %>%
    mutate(length_bucket = as.numeric(length_bucket),
           difficulty_tier = as.numeric(difficulty_tier)) %>%
    select(all_of(top10_feature_cols)) %>%
    as.matrix()
}

dtrain_top10 <- xgb.DMatrix(data = prep_top10(train_top10), label = train_top10$top10, missing = NA)
dtest_top10  <- xgb.DMatrix(data = prep_top10(test_top10),  label = test_top10$top10,  missing = NA)

xgb_model_top10 <- xgboost(
  data = dtrain_top10,
  objective = "binary:logistic",
  eval_metric = "logloss",
  nrounds = best_params$nrounds,
  max_depth = best_params$max_depth,
  eta = best_params$eta,
  min_child_weight = best_params$min_child_weight,
  subsample = best_params$subsample,
  verbose = 0
)

top10_pred_prob <- predict(xgb_model_top10, dtest_top10)
top10_roc <- roc(test_top10$top10, top10_pred_prob, quiet = TRUE)
cat("\n=== TOP10 MODEL: standard 2021-2022 holdout ===\n")
cat("AUC:", as.numeric(auc(top10_roc)), "\n")

top10_threshold <- coords(top10_roc, "best", ret = "threshold")$threshold
top10_pred_class <- ifelse(top10_pred_prob > top10_threshold, 1, 0)
confusionMatrix(factor(top10_pred_class), factor(test_top10$top10))

# Result: AUC 0.698, Balanced Accuracy 0.644 - meaningfully stronger
# and more meaningful target than made_cut ever was (best made_cut
# result was ~0.64 AUC / ~0.61 Balanced Accuracy).
#
# Validated further with a genuine backtest against all 7 real BMW
# Championships (train strictly on data before each edition's date,
# same no-leakage rule as everywhere else): mean AUC 0.70 across
# editions, ranging 0.52 (2020, plausibly the COVID-disrupted
# season) to 0.82 (2018 Aronimink). See bmw_backtest_top10.R for
# the full per-edition breakdown and each year's top model favorites
# vs. actual results.
#
# top10 (via xgb_model_top10, top10_feature_cols, prep_top10) is the
# model this project should carry forward into actually scoring the
# 2026 BMW Championship field, not the original made_cut model.

# ==============================================================
# IMPROVEMENTS 7, 9, 10: interactions / regularization / ensembling
# ==============================================================
# All three tested against the top10 target. Full code in
# improvement7_9_10.R. Results:
#
#   XGBoost (tuned), base features:      AUC 0.6964
#   XGBoost + interaction terms (#7):    AUC 0.6955  (slightly worse)
#   Plain glm (unregularized):           AUC 0.7022  <- best single model
#   LASSO / glmnet (#9):                 AUC 0.7020  (barely regularized -
#                                          kept every feature, essentially
#                                          identical to plain glm)
#   Ensemble, 50/50 glm+XGBoost avg (#10): AUC 0.7008 (worse than glm alone)
#
# Interaction features (sg_ott_recent x length_bucket, sg_app_recent x
# difficulty_tier) didn't help, same story as recency-weighting and the
# consistency feature earlier in the project. LASSO confirmed none of
# the 9 features are dead weight (nothing got shrunk to zero at the
# best-performing penalty). Ensembling underperformed its better half,
# which happens when the two models make similar mistakes rather than
# different ones.
#
# The real finding: plain logistic regression quietly beat every
# XGBoost variant on the top10 target - same as it essentially tied
# XGBoost back on the original made_cut target at the very start of
# this project. Twice now, the simpler model has held its own against
# the fancier one. Worth carrying forward: if this project continues,
# switching the final 2026 field-scoring step from XGBoost to plain
# glm is the natural next step (not yet done - see FINDINGS.md).

