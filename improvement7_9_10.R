# ==============================================================
# IMPROVEMENT 7: interaction features (top10 target)
# IMPROVEMENT 9: regularized logistic regression (glmnet/LASSO)
# IMPROVEMENT 10: ensemble glm + XGBoost
# ==============================================================
# All three tested against the top10 target (the one that actually
# matters for BMW Championship scoring), same train/test split and
# tuned XGBoost hyperparameters used throughout the project.

library(dplyr); library(readr); library(caret); library(xgboost)
library(Matrix); library(pROC); library(glmnet)

df <- read_csv("pga_training_table.csv", show_col_types = FALSE)

model_df <- df %>%
  filter(!is.na(top10), !is.na(sg_ott_recent), !is.na(length_bucket)) %>%
  mutate(length_bucket = factor(length_bucket, levels = c("short","medium","long")),
         difficulty_tier = factor(difficulty_tier, levels = c("easy","medium","hard")))

train_df <- model_df %>% filter(date < as.Date("2021-01-01"))
test_df  <- model_df %>% filter(date >= as.Date("2021-01-01"))

best_params <- list(max_depth = 3, eta = 0.05, nrounds = 200,
                     min_child_weight = 1, subsample = 0.85)

base_features <- c("sg_ott_recent", "sg_app_recent", "sg_arg_recent", "sg_putt_recent",
                    "made_cut_rate", "top10_rate", "length_bucket", "difficulty_tier",
                    "sg_ott_long_running")

prep <- function(data, cols) {
  data %>%
    mutate(length_bucket = as.numeric(length_bucket),
           difficulty_tier = as.numeric(difficulty_tier)) %>%
    select(all_of(cols)) %>%
    as.matrix()
}

fit_xgb <- function(train_data, cols) {
  dtrain <- xgb.DMatrix(data = prep(train_data, cols), label = train_data$top10, missing = NA)
  xgboost(data = dtrain, objective = "binary:logistic", eval_metric = "logloss",
          nrounds = best_params$nrounds, max_depth = best_params$max_depth,
          eta = best_params$eta, min_child_weight = best_params$min_child_weight,
          subsample = best_params$subsample, verbose = 0)
}

auc_of <- function(model, test_data, cols) {
  dtest <- xgb.DMatrix(data = prep(test_data, cols), label = test_data$top10, missing = NA)
  pred <- predict(model, dtest)
  as.numeric(auc(roc(test_data$top10, pred, quiet = TRUE)))
}

cat("========== BASELINE (for comparison) ==========\n")
base_model <- fit_xgb(train_df, base_features)
base_auc <- auc_of(base_model, test_df, base_features)
cat("Baseline top10 XGBoost AUC:", round(base_auc, 4), "\n\n")

# ==============================================================
# IMPROVEMENT 7: interaction features
# ==============================================================
# Golf logic: driving distance/power should matter MORE on long
# courses specifically, not just in general. Built as explicit
# interaction terms (numeric length_bucket x sg_ott_recent, etc.)
# so the tree-based model doesn't have to "discover" the interaction
# on its own - and, more usefully, so a linear model (Improvement 9)
# can see it directly, since linear models can't infer interactions
# unless you hand them the term.

interact_df <- function(data) {
  data %>%
    mutate(
      length_num = as.numeric(factor(length_bucket, levels = c("short","medium","long"))),
      diff_num   = as.numeric(factor(difficulty_tier, levels = c("easy","medium","hard"))),
      ott_x_length = sg_ott_recent * length_num,
      app_x_diff   = sg_app_recent * diff_num
    )
}

train_int <- interact_df(train_df)
test_int  <- interact_df(test_df)
interact_features <- c(base_features, "ott_x_length", "app_x_diff")

int_model <- fit_xgb(train_int, interact_features)
int_auc <- auc_of(int_model, test_int, interact_features)

cat("========== IMPROVEMENT 7: interaction features ==========\n")
cat("AUC with interaction terms:", round(int_auc, 4), " (baseline:", round(base_auc, 4), ")\n")
imp7 <- xgb.importance(model = int_model)
print(imp7)
cat("\n")

# ==============================================================
# IMPROVEMENT 9: regularized logistic regression (glmnet/LASSO)
# ==============================================================
# Plain glm doesn't do any regularization or feature selection.
# glmnet with alpha=1 (LASSO) can shrink weak features to exactly
# zero, which is useful both for a cleaner model and as a check on
# which features the LASSO thinks are worth keeping at all.

glmnet_prep <- function(data) {
  model.matrix(~ sg_ott_recent + sg_app_recent + sg_arg_recent + sg_putt_recent +
                 made_cut_rate + top10_rate + length_bucket + difficulty_tier +
                 sg_ott_long_running, data = data)[, -1]  # drop intercept column
}

# glmnet can't handle NA - use median imputation for this comparison only
train_imputed <- train_df %>%
  mutate(across(c(sg_ott_recent, sg_app_recent, sg_arg_recent, sg_putt_recent,
                   made_cut_rate, top10_rate, sg_ott_long_running),
                ~ ifelse(is.na(.x), median(.x, na.rm = TRUE), .x)))
test_imputed <- test_df %>%
  mutate(across(c(sg_ott_recent, sg_app_recent, sg_arg_recent, sg_putt_recent,
                   made_cut_rate, top10_rate, sg_ott_long_running),
                ~ ifelse(is.na(.x), median(train_df[[cur_column()]], na.rm = TRUE), .x)))

x_train <- glmnet_prep(train_imputed)
x_test  <- glmnet_prep(test_imputed)
y_train <- train_imputed$top10

cv_lasso <- cv.glmnet(x_train, y_train, family = "binomial", alpha = 1, nfolds = 5)
lasso_pred <- predict(cv_lasso, newx = x_test, s = "lambda.min", type = "response")[, 1]
lasso_auc <- as.numeric(auc(roc(test_imputed$top10, lasso_pred, quiet = TRUE)))

# plain (unregularized) glm on the same imputed data, for a fair comparison
plain_glm <- glm(top10 ~ sg_ott_recent + sg_app_recent + sg_arg_recent + sg_putt_recent +
                    made_cut_rate + top10_rate + length_bucket + difficulty_tier +
                    sg_ott_long_running, data = train_imputed, family = "binomial")
glm_pred <- predict(plain_glm, newdata = test_imputed, type = "response")
glm_auc <- as.numeric(auc(roc(test_imputed$top10, glm_pred, quiet = TRUE)))

cat("========== IMPROVEMENT 9: regularized logistic regression ==========\n")
cat("Plain glm AUC:", round(glm_auc, 4), "\n")
cat("LASSO (glmnet) AUC:", round(lasso_auc, 4), "\n")
cat("Best lambda:", cv_lasso$lambda.min, "\n")
cat("Coefficients at best lambda (0 = dropped by LASSO):\n")
print(coef(cv_lasso, s = "lambda.min"))
cat("\n")

# ==============================================================
# IMPROVEMENT 10: ensemble glm + XGBoost
# ==============================================================
# Simple average of the two models' predicted probabilities.
# xgb_pred_prob comes from the tuned XGBoost model (base_model,
# same base_features) so this is comparing "best single model"
# vs. "average of two different model types."

xgb_dtest <- xgb.DMatrix(data = prep(test_df, base_features), missing = NA)
xgb_pred_prob <- predict(base_model, xgb_dtest)

ensemble_pred <- (xgb_pred_prob + glm_pred) / 2
ensemble_auc <- as.numeric(auc(roc(test_df$top10, ensemble_pred, quiet = TRUE)))

cat("========== IMPROVEMENT 10: ensemble (avg of glm + XGBoost) ==========\n")
cat("XGBoost alone AUC:", round(base_auc, 4), "\n")
cat("glm alone AUC:", round(glm_auc, 4), "\n")
cat("Ensemble (50/50 average) AUC:", round(ensemble_auc, 4), "\n")

cat("\n\n================ FULL SUMMARY ================\n")
cat("Baseline XGBoost (top10):        ", round(base_auc, 4), "\n")
cat("+ interaction features:          ", round(int_auc, 4), "\n")
cat("Plain glm:                       ", round(glm_auc, 4), "\n")
cat("LASSO (glmnet):                  ", round(lasso_auc, 4), "\n")
cat("Ensemble (glm + XGBoost):        ", round(ensemble_auc, 4), "\n")
