# ==============================================================
# IMPROVEMENT 5: Consistency/variance feature (sg_total_sd)
# ==============================================================
# Same tuned hyperparameters as Improvement #3 for both models,
# so any AUC difference is attributable ONLY to adding sg_total_sd
# as a 10th feature - not to different tuning.

library(dplyr); library(readr); library(caret); library(xgboost)
library(Matrix); library(pROC)

df <- read_csv("pga_training_table.csv", show_col_types = FALSE)

model_df <- df %>%
  filter(!is.na(made_cut), !is.na(sg_total_recent), !is.na(length_bucket)) %>%
  mutate(length_bucket = factor(length_bucket, levels = c("short","medium","long")),
         difficulty_tier = factor(difficulty_tier, levels = c("easy","medium","hard")))

train_df <- model_df %>% filter(date < as.Date("2021-01-01"))
test_df  <- model_df %>% filter(date >= as.Date("2021-01-01"))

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
  dtrain <- xgb.DMatrix(data = prep(train_df), label = train_df$made_cut, missing = NA)
  dtest  <- xgb.DMatrix(data = prep(test_df),  label = test_df$made_cut,  missing = NA)

  model <- xgboost(
    data = dtrain, objective = "binary:logistic", eval_metric = "logloss",
    nrounds = best_params$nrounds, max_depth = best_params$max_depth,
    eta = best_params$eta, min_child_weight = best_params$min_child_weight,
    subsample = best_params$subsample, verbose = 0
  )

  pred_prob <- predict(model, dtest)
  roc_obj <- roc(test_df$made_cut, pred_prob, quiet = TRUE)
  auc_val <- as.numeric(auc(roc_obj))
  threshold <- coords(roc_obj, "best", ret = "threshold")$threshold
  pred_class <- ifelse(pred_prob > threshold, 1, 0)
  cm <- confusionMatrix(factor(pred_class), factor(test_df$made_cut))

  cat("\n==============================\n", label, "\n")
  cat("AUC:", round(auc_val, 4), " Accuracy:", round(cm$overall["Accuracy"], 4),
      " Balanced Acc:", round(cm$byClass["Balanced Accuracy"], 4),
      " Kappa:", round(cm$overall["Kappa"], 4), "\n")

  if (label != "") {
    imp <- xgb.importance(model = model)
    print(imp)
  }
  list(auc = auc_val, cm = cm)
}

baseline_features <- c("sg_ott_recent", "sg_app_recent", "sg_arg_recent", "sg_putt_recent",
                        "made_cut_rate", "top10_rate", "length_bucket", "difficulty_tier",
                        "sg_ott_long_running")

plus_sd_features <- c(baseline_features, "sg_total_sd")

model_df_sd <- model_df %>% filter(!is.na(sg_total_sd))
train_df_sd <- model_df_sd %>% filter(date < as.Date("2021-01-01"))
test_df_sd  <- model_df_sd %>% filter(date >= as.Date("2021-01-01"))

cat("Rows with sg_total_sd available - train:", nrow(train_df_sd), " test:", nrow(test_df_sd), "\n")

# Refit baseline on the SAME (sd-available) row subset so the comparison
# isn't confounded by different sample sizes
result_baseline <- fit_and_eval(train_df_sd, test_df_sd, baseline_features, "MODEL A: Baseline (9 features, same rows as B)")
result_plus_sd  <- fit_and_eval(train_df_sd, test_df_sd, plus_sd_features,  "MODEL B: Baseline + sg_total_sd (10 features)")

cat("\n\n================ SUMMARY ================\n")
cat("Model A (baseline)        AUC:", round(result_baseline$auc, 4), "\n")
cat("Model B (+ consistency)   AUC:", round(result_plus_sd$auc, 4), "\n")
cat("Difference (B - A):", round(result_plus_sd$auc - result_baseline$auc, 4), "\n")
