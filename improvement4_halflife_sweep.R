# ==============================================================
# Follow-up: sweep several half-life values to check whether
# half_life=2 was just too aggressive a decay, or whether
# recency-weighting genuinely doesn't help this dataset/target.
# ==============================================================

library(dplyr); library(readr); library(zoo); library(caret)
library(xgboost); library(Matrix); library(pROC)

df <- read_csv("pga_training_table.csv", show_col_types = FALSE)
window_size <- 6

make_ewm_features <- function(df, half_life) {
  decay <- 0.5^(1 / half_life)
  ewm_mean <- function(x) {
    n <- length(x)
    weights <- decay^((n - 1):0)
    ok <- !is.na(x)
    if (sum(ok) == 0) return(NA_real_)
    weighted.mean(x[ok], weights[ok])
  }
  df %>%
    group_by(player) %>%
    arrange(date, .by_group = TRUE) %>%
    mutate(
      sg_ott_hl   = lag(rollapplyr(sg_ott,   width = window_size, FUN = ewm_mean, fill = NA, partial = TRUE)),
      sg_app_hl   = lag(rollapplyr(sg_app,   width = window_size, FUN = ewm_mean, fill = NA, partial = TRUE)),
      sg_arg_hl   = lag(rollapplyr(sg_arg,   width = window_size, FUN = ewm_mean, fill = NA, partial = TRUE)),
      sg_putt_hl  = lag(rollapplyr(sg_putt,  width = window_size, FUN = ewm_mean, fill = NA, partial = TRUE)),
      made_cut_hl = lag(rollapplyr(made_cut, width = window_size, FUN = ewm_mean, fill = NA, partial = TRUE)),
      top10_hl    = lag(rollapplyr(top10,    width = window_size, FUN = ewm_mean, fill = NA, partial = TRUE))
    ) %>%
    ungroup()
}

best_params <- list(max_depth = 3, eta = 0.05, nrounds = 200,
                     min_child_weight = 1, subsample = 0.85)

evaluate_half_life <- function(half_life) {
  d <- make_ewm_features(df, half_life)

  model_df <- d %>%
    filter(!is.na(made_cut), !is.na(sg_ott_hl), !is.na(length_bucket)) %>%
    mutate(length_bucket = factor(length_bucket, levels = c("short","medium","long")),
           difficulty_tier = factor(difficulty_tier, levels = c("easy","medium","hard")))

  train_df <- model_df %>% filter(date < as.Date("2021-01-01"))
  test_df  <- model_df %>% filter(date >= as.Date("2021-01-01"))

  feature_cols <- c("sg_ott_hl", "sg_app_hl", "sg_arg_hl", "sg_putt_hl",
                     "made_cut_hl", "top10_hl", "length_bucket", "difficulty_tier",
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
  auc_val <- as.numeric(auc(roc(test_df$made_cut, pred_prob, quiet = TRUE)))
  cat("half_life =", half_life, " -> AUC =", round(auc_val, 4), " (n_train =", nrow(train_df), ", n_test =", nrow(test_df), ")\n")
  auc_val
}

half_lives <- c(1, 2, 3, 4, 6, 8, 12)
results <- sapply(half_lives, evaluate_half_life)

cat("\n================ SWEEP SUMMARY ================\n")
print(data.frame(half_life = half_lives, auc = results))
cat("\nFor reference, flat 6-tournament mean AUC was 0.6154\n")
