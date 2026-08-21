# ==============================================================
# IMPROVEMENT 8 (fast-tracked): switch target from made_cut to top10
# ==============================================================
# made_cut is meaningless for the BMW Championship itself (no-cut
# playoff event, made_cut=1 for 100% of every field, always - see
# bmw_backtest.R). top10 is a real, varying outcome there (78 of 481
# BMW rows across 2015-2021), so it's the target that actually
# matters for this project's real goal. This script:
#   1) Evaluates a top10 model on the standard 2021-2022 holdout,
#      for comparison against the made_cut model's numbers
#   2) Re-runs the BMW Championship backtest using top10 as target
# Same tuned hyperparameters and features as before throughout.
# ==============================================================

library(dplyr); library(readr); library(caret); library(xgboost)
library(Matrix); library(pROC)

df <- read_csv("pga_training_table.csv", show_col_types = FALSE)

model_df <- df %>%
  mutate(length_bucket = factor(length_bucket, levels = c("short","medium","long")),
         difficulty_tier = factor(difficulty_tier, levels = c("easy","medium","hard")))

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

fit_model <- function(train_data, label_col) {
  dtrain <- xgb.DMatrix(data = prep(train_data), label = train_data[[label_col]], missing = NA)
  xgboost(
    data = dtrain, objective = "binary:logistic", eval_metric = "logloss",
    nrounds = best_params$nrounds, max_depth = best_params$max_depth,
    eta = best_params$eta, min_child_weight = best_params$min_child_weight,
    subsample = best_params$subsample, verbose = 0
  )
}

# ------------------------------------------------------------
# PART 1: standard holdout, target = top10
# ------------------------------------------------------------
top10_df <- model_df %>%
  filter(!is.na(top10), !is.na(sg_ott_recent), !is.na(length_bucket))

train_top10 <- top10_df %>% filter(date < as.Date("2021-01-01"))
test_top10  <- top10_df %>% filter(date >= as.Date("2021-01-01"))

cat("top10 base rate - train:", round(mean(train_top10$top10), 3),
    " test:", round(mean(test_top10$top10), 3), "\n")

model_top10 <- fit_model(train_top10, "top10")
dtest_top10 <- xgb.DMatrix(data = prep(test_top10), label = test_top10$top10, missing = NA)
pred_prob <- predict(model_top10, dtest_top10)
roc_obj <- roc(test_top10$top10, pred_prob, quiet = TRUE)
auc_val <- as.numeric(auc(roc_obj))
threshold <- coords(roc_obj, "best", ret = "threshold")$threshold
pred_class <- ifelse(pred_prob > threshold, 1, 0)
cm <- confusionMatrix(factor(pred_class), factor(test_top10$top10))

cat("\n================ TOP10 MODEL - standard 2021-2022 holdout ================\n")
cat("AUC:", round(auc_val, 4), " Balanced Acc:", round(cm$byClass["Balanced Accuracy"], 4),
    " Kappa:", round(cm$overall["Kappa"], 4), "\n")
cat("(for reference, made_cut model on this same holdout: AUC 0.615-0.640, Balanced Acc ~0.59-0.61)\n")

# ------------------------------------------------------------
# PART 2: BMW Championship backtest, target = top10
# ------------------------------------------------------------
bmw_rows <- model_df %>% filter(grepl("BMW", `tournament name`, ignore.case = TRUE))
editions <- bmw_rows %>% distinct(season, course, date) %>% arrange(date)

results <- data.frame()

for (i in seq_len(nrow(editions))) {
  ed_date <- editions$date[i]; ed_season <- editions$season[i]; ed_course <- editions$course[i]

  train_data <- model_df %>% filter(date < ed_date, !is.na(top10), !is.na(sg_ott_recent))
  test_data  <- bmw_rows %>% filter(date == ed_date, !is.na(top10), !is.na(sg_ott_recent))

  if (nrow(train_data) < 500 || nrow(test_data) < 20) {
    cat("Skipping", ed_season, ed_course, "\n"); next
  }

  model <- fit_model(train_data, "top10")
  dtest <- xgb.DMatrix(data = prep(test_data), label = test_data$top10, missing = NA)
  pred_prob <- predict(model, dtest)

  roc_obj <- tryCatch(roc(test_data$top10, pred_prob, quiet = TRUE), error = function(e) NULL)
  auc_val <- if (!is.null(roc_obj)) as.numeric(auc(roc_obj)) else NA

  test_data$pred_prob <- pred_prob
  top5 <- test_data %>% arrange(desc(pred_prob)) %>% select(player, pred_prob, top10, pos) %>% head(5)

  cat("\n---", ed_season, "-", ed_course, "---\n")
  cat("AUC:", round(auc_val, 3), "  Actual top-10 rate:", round(mean(test_data$top10), 3), "\n")
  cat("Top 5 model favorites for a top-10 finish:\n")
  print(top5)

  results <- rbind(results, data.frame(season = ed_season, course = ed_course,
                                        n_field = nrow(test_data), auc = auc_val))
}

cat("\n\n================ BMW TOP-10 BACKTEST SUMMARY ================\n")
print(results)
cat("\nMean AUC across editions:", mean(results$auc, na.rm = TRUE), "\n")
