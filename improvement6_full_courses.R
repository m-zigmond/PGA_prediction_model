# ==============================================================
# IMPROVEMENT 6: Extend course_characteristics.csv to all 92 courses
# ==============================================================
# Before: only the top 25 courses (by row count) had characteristics,
# leaving ~11,000 rows with NA length_bucket/difficulty_tier - those
# rows still trained fine (XGBoost handles NA), but had zero course-fit
# signal. Now all 92 courses are covered. Same tuned hyperparameters
# as Improvement #3, so any AUC difference is attributable only to
# the added course coverage.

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
cat("(Compare to Improvement #3's 17,924 / 5,026 with only 25 courses covered)\n")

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

cat("\n================ RESULT (full 92-course coverage) ================\n")
cat("AUC:", round(auc_val, 4), "\n")
cat("Accuracy:", round(cm$overall["Accuracy"], 4), "\n")
cat("Balanced Accuracy:", round(cm$byClass["Balanced Accuracy"], 4), "\n")
cat("Kappa:", round(cm$overall["Kappa"], 4), "\n")
cat("\nFor reference, Improvement #3 (top-25 courses only): AUC 0.615, Balanced Acc 0.588, Kappa 0.173\n")

imp <- xgb.importance(model = model)
print(imp)
