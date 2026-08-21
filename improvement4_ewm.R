# ==============================================================
# IMPROVEMENT 4: Recency-weighted (EWMA) rolling stats vs. flat mean
# ==============================================================
# Same tuned hyperparameters as Improvement #3 (max_depth=3, eta=0.05,
# nrounds=200, min_child_weight=1, subsample=0.85) for both models,
# so any AUC difference is attributable ONLY to swapping the flat
# 6-tournament mean features for exponentially-weighted ones -
# not to different tuning.

library(dplyr); library(readr); library(caret); library(xgboost)
library(Matrix); library(pROC)

df <- read_csv("pga_training_table.csv", show_col_types = FALSE)

model_df <- df %>%
  filter(!is.na(made_cut), !is.na(sg_total_recent), !is.na(length_bucket)) %>%
  mutate(length_bucket = factor(length_bucket, levels = c("short","medium","long")),
         difficulty_tier = factor(difficulty_tier, levels = c("easy","medium","hard")))

train_df <- model_df %>% filter(date < as.Date("2021-01-01"))
test_df  <- model_df %>% filter(date >= as.Date("2021-01-01"))

cat("Train rows:", nrow(train_df), " Test rows:", nrow(test_df), "\n")

best_params <- list(max_depth = 3, eta = 0.05, nrounds = 200,
                     min_child_weight = 1, subsample = 0.85)

fit_and_eval <- function(train_df, test_df, feature_cols, label = "") {
  prep <- function(data) {
    data %>%
      mutate(length_bucket = as.numeric(length_bucket),
             difficulty_tier = as.numeric(difficulty_tier)) %>%
      select(all_of(feature_cols)) %>%
      as.matrix()
  }

  train_matrix <- prep(train_df)
  test_matrix  <- prep(test_df)
  train_label  <- train_df$made_cut
  test_label   <- test_df$made_cut

  dtrain <- xgb.DMatrix(data = train_matrix, label = train_label, missing = NA)
  dtest  <- xgb.DMatrix(data = test_matrix,  label = test_label,  missing = NA)

  model <- xgboost(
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

  pred_prob <- predict(model, dtest)
  roc_obj <- roc(test_label, pred_prob, quiet = TRUE)
  auc_val <- as.numeric(auc(roc_obj))

  threshold <- coords(roc_obj, "best", ret = "threshold")$threshold
  pred_class <- ifelse(pred_prob > threshold, 1, 0)
  cm <- confusionMatrix(factor(pred_class), factor(test_label))

  imp <- xgb.importance(model = model)

  cat("\n==============================\n")
  cat(label, "\n")
  cat("AUC:", round(auc_val, 4), "\n")
  cat("Accuracy:", round(cm$overall["Accuracy"], 4), "\n")
  cat("Balanced Accuracy:", round(cm$byClass["Balanced Accuracy"], 4), "\n")
  cat("Kappa:", round(cm$overall["Kappa"], 4), "\n")
  cat("Sensitivity:", round(cm$byClass["Sensitivity"], 4), "\n")
  cat("Specificity:", round(cm$byClass["Specificity"], 4), "\n")
  cat("\nFeature importance:\n")
  print(imp)

  list(auc = auc_val, cm = cm, importance = imp, model = model)
}

# ------------------------------------------------------------
# Model A: flat 6-tournament mean (Improvement #3's tuned model,
# reproduced here on the freshly-deduplicated data for a fair
# baseline comparison)
# ------------------------------------------------------------
flat_features <- c("sg_ott_recent", "sg_app_recent", "sg_arg_recent", "sg_putt_recent",
                    "made_cut_rate", "top10_rate", "length_bucket", "difficulty_tier",
                    "sg_ott_long_running")

result_flat <- fit_and_eval(train_df, test_df, flat_features, "MODEL A: Flat 6-tournament mean")

# ------------------------------------------------------------
# Model B: exponentially-weighted (recency-weighted) equivalent
# ------------------------------------------------------------
ewm_features <- c("sg_ott_ewm", "sg_app_ewm", "sg_arg_ewm", "sg_putt_ewm",
                   "made_cut_ewm", "top10_ewm", "length_bucket", "difficulty_tier",
                   "sg_ott_long_running")

# Some rows may have NA ewm but non-NA flat (or vice versa) depending
# on exact data availability - drop rows missing the ewm features too
model_df_ewm <- model_df %>% filter(!is.na(sg_total_ewm))
train_df_ewm <- model_df_ewm %>% filter(date < as.Date("2021-01-01"))
test_df_ewm  <- model_df_ewm %>% filter(date >= as.Date("2021-01-01"))

result_ewm <- fit_and_eval(train_df_ewm, test_df_ewm, ewm_features, "MODEL B: Recency-weighted (EWMA, half-life=2)")

# ------------------------------------------------------------
# Summary
# ------------------------------------------------------------
cat("\n\n================ SUMMARY ================\n")
cat("Model A (flat mean)      AUC:", round(result_flat$auc, 4), "\n")
cat("Model B (recency-weighted) AUC:", round(result_ewm$auc, 4), "\n")
cat("Difference (B - A):", round(result_ewm$auc - result_flat$auc, 4), "\n")
