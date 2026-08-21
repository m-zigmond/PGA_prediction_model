# ==============================================================
# BONUS: Backtest against the 7 real BMW Championships in the data
# (2015 Conway Farms, 2016 Crooked Stick, 2017 Conway Farms,
#  2018 Aronimink, 2019 Medinah, 2020 Olympia Fields, 2021 Caves Valley)
#
# For each edition, train a model using ONLY data from before that
# tournament's date (same no-leakage rule as everywhere else in this
# project), then predict made-cut for that tournament's field and
# compare to what actually happened.
# ==============================================================

library(dplyr); library(readr); library(caret); library(xgboost)
library(Matrix); library(pROC)

df <- read_csv("pga_training_table.csv", show_col_types = FALSE)

model_df <- df %>%
  mutate(length_bucket = factor(length_bucket, levels = c("short","medium","long")),
         difficulty_tier = factor(difficulty_tier, levels = c("easy","medium","hard")))

bmw_rows <- model_df %>% filter(grepl("BMW", `tournament name`, ignore.case = TRUE))

editions <- bmw_rows %>% distinct(season, course, date) %>% arrange(date)
print(editions)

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

results <- data.frame()

for (i in seq_len(nrow(editions))) {
  ed_date <- editions$date[i]
  ed_season <- editions$season[i]
  ed_course <- editions$course[i]

  train_data <- model_df %>% filter(date < ed_date, !is.na(made_cut), !is.na(sg_ott_recent))
  test_data  <- bmw_rows %>% filter(date == ed_date, !is.na(made_cut), !is.na(sg_ott_recent))

  if (nrow(train_data) < 500 || nrow(test_data) < 20) {
    cat("Skipping", ed_season, ed_course, "- not enough data (train:", nrow(train_data), " test:", nrow(test_data), ")\n")
    next
  }

  dtrain <- xgb.DMatrix(data = prep(train_data), label = train_data$made_cut, missing = NA)
  dtest  <- xgb.DMatrix(data = prep(test_data),  label = test_data$made_cut,  missing = NA)

  model <- xgboost(
    data = dtrain, objective = "binary:logistic", eval_metric = "logloss",
    nrounds = best_params$nrounds, max_depth = best_params$max_depth,
    eta = best_params$eta, min_child_weight = best_params$min_child_weight,
    subsample = best_params$subsample, verbose = 0
  )

  pred_prob <- predict(model, dtest)
  roc_obj <- roc(test_data$made_cut, pred_prob, quiet = TRUE)
  auc_val <- tryCatch(as.numeric(auc(roc_obj)), error = function(e) NA)
  pred_class <- ifelse(pred_prob > 0.5, 1, 0)
  accuracy <- mean(pred_class == test_data$made_cut)

  results <- rbind(results, data.frame(
    season = ed_season, course = ed_course, n_train = nrow(train_data),
    n_field = nrow(test_data), auc = auc_val, accuracy = accuracy
  ))

  cat("\n---", ed_season, "-", ed_course, "---\n")
  cat("Trained on", nrow(train_data), "prior rows, predicted", nrow(test_data), "players\n")
  cat("Accuracy:", round(accuracy, 3), " AUC:", round(auc_val, 3), "\n")

  # Show top 5 players the model was MOST confident would make the cut
  test_data$pred_prob <- pred_prob
  top5 <- test_data %>% arrange(desc(pred_prob)) %>%
    select(player, pred_prob, made_cut, pos) %>% head(5)
  cat("Top 5 model favorites (predicted probability of making the cut):\n")
  print(top5)
}

cat("\n\n================ BMW CHAMPIONSHIP BACKTEST SUMMARY ================\n")
print(results)
cat("\nMean accuracy across editions:", mean(results$accuracy), "\n")
cat("Mean AUC across editions:", mean(results$auc, na.rm = TRUE), "\n")
