# ==============================================================
# IMPROVEMENT 6 (rigor check): isolate the effect of extending
# course_characteristics.csv from the effect of simply having a
# larger training/test set now that more rows have a course match.
#
# Approach: train two models (25-course-only features vs full-92
# features - same underlying pipeline, same tuned hyperparameters)
# but evaluate BOTH on the exact same held-out rows: the subset of
# 2021-2022 rows that had a course match under the OLD (top-25)
# characteristics file. That isolates "did filling in the missing
# course data change predictions for the rows we could already
# evaluate before" - a fair apples-to-apples test - separately from
# "do we now have more usable data overall" (which is a separate,
# also-real benefit, just not what this script measures).
# ==============================================================

library(dplyr); library(readr); library(caret); library(xgboost)
library(Matrix); library(pROC)

df <- read_csv("pga_training_table.csv", show_col_types = FALSE)          # full 92-course version
old_chars <- read_csv("course_characteristics_additions.csv", show_col_types = FALSE)  # the 67 we just added
new_course_names <- old_chars$course

model_df <- df %>%
  filter(!is.na(made_cut), !is.na(length_bucket)) %>%
  mutate(length_bucket = factor(length_bucket, levels = c("short","medium","long")),
         difficulty_tier = factor(difficulty_tier, levels = c("easy","medium","hard")))

train_df_full <- model_df %>% filter(date < as.Date("2021-01-01"), !is.na(sg_total_recent))
test_df_full  <- model_df %>% filter(date >= as.Date("2021-01-01"), !is.na(sg_total_recent))

# The common test set: rows whose course was ALREADY matched before
# (i.e. NOT one of the 67 newly-added courses)
common_test_df <- test_df_full %>% filter(!(course %in% new_course_names))
cat("Common test rows (same course coverage as before):", nrow(common_test_df), "\n")
cat("(compare to Improvement #3's original 5,026 test rows - should be close)\n")

best_params <- list(max_depth = 3, eta = 0.05, nrounds = 200,
                     min_child_weight = 1, subsample = 0.85)
feature_cols <- c("sg_ott_recent", "sg_app_recent", "sg_arg_recent", "sg_putt_recent",
                   "made_cut_rate", "top10_rate", "length_bucket", "difficulty_tier",
                   "sg_ott_long_running")

prep <- function(data) {
  data %>%
    mutate(length_bucket = as.numeric(length_bucket),
           difficulty_tier = as.numeric(difficulty_tier)) %>%
    select(all_of(feature_cols)) %>%
    as.matrix()
}

fit_model <- function(train_data) {
  dtrain <- xgb.DMatrix(data = prep(train_data), label = train_data$made_cut, missing = NA)
  xgboost(
    data = dtrain, objective = "binary:logistic", eval_metric = "logloss",
    nrounds = best_params$nrounds, max_depth = best_params$max_depth,
    eta = best_params$eta, min_child_weight = best_params$min_child_weight,
    subsample = best_params$subsample, verbose = 0
  )
}

eval_on <- function(model, test_data, label) {
  dtest <- xgb.DMatrix(data = prep(test_data), label = test_data$made_cut, missing = NA)
  pred_prob <- predict(model, dtest)
  roc_obj <- roc(test_data$made_cut, pred_prob, quiet = TRUE)
  auc_val <- as.numeric(auc(roc_obj))
  threshold <- coords(roc_obj, "best", ret = "threshold")$threshold
  pred_class <- ifelse(pred_prob > threshold, 1, 0)
  cm <- confusionMatrix(factor(pred_class), factor(test_data$made_cut))
  cat("\n", label, "\n")
  cat("AUC:", round(auc_val, 4), " Balanced Acc:", round(cm$byClass["Balanced Accuracy"], 4),
      " Kappa:", round(cm$overall["Kappa"], 4), "\n")
  auc_val
}

# Model A: trained only on rows whose course was covered before (old 25-course world)
train_old_coverage <- train_df_full %>% filter(!(course %in% new_course_names))
model_old <- fit_model(train_old_coverage)
auc_old <- eval_on(model_old, common_test_df, "MODEL A: trained + evaluated on OLD 25-course-only rows (apples-to-apples with Improvement #3)")

# Model B: trained on the FULL 92-course data, but evaluated on the SAME common test rows
model_new <- fit_model(train_df_full)
auc_new <- eval_on(model_new, common_test_df, "MODEL B: trained on FULL 92-course data, evaluated on the SAME common test rows")

cat("\n\n================ ISOLATED COMPARISON (same test rows both times) ================\n")
cat("Model A (old, 25-course training data)  AUC:", round(auc_old, 4), "\n")
cat("Model B (new, full 92-course training data) AUC:", round(auc_new, 4), "\n")
cat("Difference (B - A):", round(auc_new - auc_old, 4), "\n")
cat("\nIf this difference is small/near-zero, the earlier 0.615->0.640 jump was mostly\n")
cat("about having MORE rows to train/test on, not better course-fit signal per se.\n")
cat("If this difference is still meaningfully positive, the richer course data is\n")
cat("genuinely teaching the model something even for courses it already knew.\n")
