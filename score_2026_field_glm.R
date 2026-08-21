# ==============================================================
# Re-score the real 2026 field with plain glm instead of XGBoost,
# since glm came out ahead in the final model comparison
# (improvement7_9_10.R). Same inputs as score_2026_field.R -
# just a different final model.
# ==============================================================

library(dplyr); library(readr)

df <- read_csv("pga_training_table.csv", show_col_types = FALSE)
field <- read_csv("field_2026.csv", show_col_types = FALSE)
current_sg <- read_csv("current_sg_stats_2026.csv", show_col_types = FALSE, na = "NA")

current_sg <- current_sg %>%
  group_by(player) %>%
  summarise(sg_ott_current = first(na.omit(sg_ott_current)),
            sg_app_current = first(na.omit(sg_app_current)), .groups = "drop")

course_fit <- df %>%
  filter(player %in% field$player) %>%
  group_by(player) %>%
  filter(date == max(date)) %>%
  ungroup() %>%
  select(player, sg_ott_long_running)

field <- field %>%
  mutate(
    standing_pct = 1 - (fedex_standing - 1) / (max(fedex_standing) - 1),
    made_cut_rate = 0.55 + 0.40 * standing_pct,
    top10_rate    = 0.05 + 0.40 * standing_pct
  )

course_chars <- read_csv("course_characteristics.csv", show_col_types = FALSE)
bellerive <- course_chars %>% filter(grepl("Bellerive", course))

scoring_df <- field %>%
  left_join(current_sg, by = "player") %>%
  left_join(course_fit, by = "player") %>%
  mutate(
    length_bucket = factor(bellerive$length_bucket, levels = c("short","medium","long")),
    difficulty_tier = factor(bellerive$difficulty_tier, levels = c("easy","medium","hard")),
    sg_arg_recent = NA_real_,
    sg_putt_recent = NA_real_
  ) %>%
  rename(sg_ott_recent = sg_ott_current, sg_app_recent = sg_app_current)

# ------------------------------------------------------------
# Train plain glm on ALL historical data, same features as the
# XGBoost version. glm can't handle NA in predictors natively, so
# missing values are median-imputed using the TRAINING data's
# medians (same approach used in improvement7_9_10.R) - applied to
# both the training data and the 2026 field being scored.
# ------------------------------------------------------------
model_df <- df %>%
  filter(!is.na(top10), !is.na(length_bucket)) %>%
  mutate(length_bucket = factor(length_bucket, levels = c("short","medium","long")),
         difficulty_tier = factor(difficulty_tier, levels = c("easy","medium","hard")))

impute_cols <- c("sg_ott_recent", "sg_app_recent", "sg_arg_recent", "sg_putt_recent",
                  "made_cut_rate", "top10_rate", "sg_ott_long_running")

train_medians <- sapply(model_df[impute_cols], median, na.rm = TRUE)
cat("Training medians used for imputation:\n"); print(train_medians)

impute_with <- function(data, medians) {
  for (col in names(medians)) {
    data[[col]][is.na(data[[col]])] <- medians[[col]]
  }
  data
}

model_df_imputed <- impute_with(model_df, train_medians)
scoring_df_imputed <- impute_with(scoring_df, train_medians)

cat("\nField rows needing at least one imputed value:",
    sum(rowSums(is.na(scoring_df[impute_cols])) > 0), "of", nrow(scoring_df), "\n")

final_glm <- glm(top10 ~ sg_ott_recent + sg_app_recent + sg_arg_recent + sg_putt_recent +
                    made_cut_rate + top10_rate + length_bucket + difficulty_tier +
                    sg_ott_long_running,
                  data = model_df_imputed, family = "binomial")

scoring_df_imputed$pred_top10_prob_glm <- predict(final_glm, newdata = scoring_df_imputed, type = "response")

results_glm <- scoring_df_imputed %>%
  arrange(desc(pred_top10_prob_glm)) %>%
  select(player, fedex_standing, pred_top10_prob_glm)

cat("\n\n================ 2026 BMW CHAMPIONSHIP - GLM PREDICTIONS ================\n")
print(results_glm, n = 50)

write_csv(results_glm, "bmw_2026_predictions_glm.csv")

# ------------------------------------------------------------
# Compare to the XGBoost version already saved
# ------------------------------------------------------------
xgb_results <- read_csv("bmw_2026_predictions.csv", show_col_types = FALSE) %>%
  select(player, pred_top10_prob_xgb = pred_top10_prob)

comparison <- results_glm %>%
  left_join(xgb_results, by = "player") %>%
  mutate(rank_glm = row_number()) %>%
  arrange(desc(pred_top10_prob_xgb)) %>%
  mutate(rank_xgb = row_number()) %>%
  arrange(rank_glm)

cat("\n\n================ GLM vs XGBOOST RANK COMPARISON (top 15 by glm) ================\n")
print(comparison %>% select(player, rank_glm, rank_xgb, pred_top10_prob_glm, pred_top10_prob_xgb) %>% head(15))

cat("\nSpearman rank correlation between the two models' rankings:",
    cor(comparison$rank_glm, comparison$rank_xgb, method = "spearman"), "\n")
