# ==============================================================
# SCORE THE REAL 2026 BMW CHAMPIONSHIP FIELD
# ==============================================================
# Inputs:
#  - field_2026.csv: real 50-player field + FedEx Cup standing,
#    sourced via live web search (Aug 2026)
#  - current_sg_stats_2026.csv: real current-season SG:OTT and
#    SG:Approach values, transcribed from PGA Tour's official
#    stats site (screenshots provided by the user, Aug 2026)
#  - historical pga_training_table.csv: used ONLY for each
#    player's real historical course-fit signal (sg_ott_long_running)
#    where they have 2014-2022 rows
#
# IMPORTANT CAVEATS (be upfront about these in any writeup):
#  1. made_cut_rate and top10_rate - the model's #1 and #2 most
#     important features - are NOT directly measured here (no
#     "cuts made / top 10s" stat category was available on the
#     source site). They are APPROXIMATED from each player's FedEx
#     Cup standing (a reasonable proxy, since standing is itself
#     built from cuts/top10s/wins - but it is a proxy, not measured
#     data. Flagged clearly below and in output.
#  2. sg_arg_recent (around-the-green) and sg_putt_recent (putting)
#     were NOT collected (lowest-importance features, skipped per
#     time budget) - left NA, handled natively by XGBoost.
#  3. sg_ott_long_running (course-fit) only exists for the ~33-36
#     field players who also appear in the 2014-2022 historical
#     data; newer tour players get NA here.
#  4. course characteristics for Bellerive come from
#     course_characteristics.csv (flagged unverified in that file -
#     spot-check before using in a published writeup).
# ==============================================================

library(dplyr); library(readr); library(xgboost); library(Matrix)

df <- read_csv("pga_training_table.csv", show_col_types = FALSE)
field <- read_csv("field_2026.csv", show_col_types = FALSE)
current_sg <- read_csv("current_sg_stats_2026.csv", show_col_types = FALSE, na = "NA")

# Some players appear twice across the two source stat pages
# (once with an OTT value, once with an APP value) - collapse to
# one row per player, keeping whichever non-NA value exists.
current_sg <- current_sg %>%
  group_by(player) %>%
  summarise(
    sg_ott_current = first(na.omit(sg_ott_current)),
    sg_app_current = first(na.omit(sg_app_current)),
    .groups = "drop"
  )

# ------------------------------------------------------------
# Real historical course-fit signal, where available
# ------------------------------------------------------------
course_fit <- df %>%
  filter(player %in% field$player) %>%
  group_by(player) %>%
  filter(date == max(date)) %>%   # most recent historical row = latest running value
  ungroup() %>%
  select(player, sg_ott_long_running)

# ------------------------------------------------------------
# made_cut_rate / top10_rate proxy from FedEx Cup standing
# (documented limitation - see header comment)
# ------------------------------------------------------------
field <- field %>%
  mutate(
    standing_pct = 1 - (fedex_standing - 1) / (max(fedex_standing) - 1),  # 1 = best, 0 = worst in this field
    made_cut_rate_proxy = 0.55 + 0.40 * standing_pct,   # roughly 0.55-0.95 range
    top10_rate_proxy    = 0.05 + 0.40 * standing_pct    # roughly 0.05-0.45 range
  )

# ------------------------------------------------------------
# Bellerive course characteristics
# ------------------------------------------------------------
course_chars <- read_csv("course_characteristics.csv", show_col_types = FALSE)
bellerive <- course_chars %>% filter(grepl("Bellerive", course))
cat("Bellerive characteristics used:\n"); print(bellerive)

# ------------------------------------------------------------
# Assemble the scoring table
# ------------------------------------------------------------
scoring_df <- field %>%
  left_join(current_sg, by = "player") %>%
  left_join(course_fit, by = "player") %>%
  mutate(
    length_bucket = factor(bellerive$length_bucket, levels = c("short","medium","long")),
    difficulty_tier = factor(bellerive$difficulty_tier, levels = c("easy","medium","hard")),
    # not collected this round - NA is handled natively by the model
    sg_arg_recent = NA_real_,
    sg_putt_recent = NA_real_
  ) %>%
  rename(sg_ott_recent = sg_ott_current, sg_app_recent = sg_app_current,
         made_cut_rate = made_cut_rate_proxy, top10_rate = top10_rate_proxy)

cat("\nPlayers with real current SG:OTT data:", sum(!is.na(scoring_df$sg_ott_recent)), "of", nrow(scoring_df), "\n")
cat("Players with real current SG:APP data:", sum(!is.na(scoring_df$sg_app_recent)), "of", nrow(scoring_df), "\n")
cat("Players with historical course-fit data:", sum(!is.na(scoring_df$sg_ott_long_running)), "of", nrow(scoring_df), "\n")

# ------------------------------------------------------------
# Train the final top10 model on ALL historical data (no holdout
# needed now - we're scoring a real future event, not evaluating)
# ------------------------------------------------------------
model_df <- df %>%
  filter(!is.na(top10), !is.na(length_bucket)) %>%
  mutate(length_bucket = factor(length_bucket, levels = c("short","medium","long")),
         difficulty_tier = factor(difficulty_tier, levels = c("easy","medium","hard")))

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

best_params <- list(max_depth = 3, eta = 0.05, nrounds = 200,
                     min_child_weight = 1, subsample = 0.85)

dtrain_final <- xgb.DMatrix(data = prep(model_df), label = model_df$top10, missing = NA)
final_model <- xgboost(
  data = dtrain_final, objective = "binary:logistic", eval_metric = "logloss",
  nrounds = best_params$nrounds, max_depth = best_params$max_depth,
  eta = best_params$eta, min_child_weight = best_params$min_child_weight,
  subsample = best_params$subsample, verbose = 0
)

# ------------------------------------------------------------
# Score the 2026 field
# ------------------------------------------------------------
dfield <- xgb.DMatrix(data = prep(scoring_df), missing = NA)
scoring_df$pred_top10_prob <- predict(final_model, dfield)

results <- scoring_df %>%
  arrange(desc(pred_top10_prob)) %>%
  select(player, fedex_standing, pred_top10_prob, sg_ott_recent, sg_app_recent, sg_ott_long_running)

cat("\n\n================ 2026 BMW CHAMPIONSHIP - MODEL PREDICTIONS ================\n")
cat("(predicted probability of a top-10 finish at Bellerive Country Club)\n\n")
print(results, n = 50)

write_csv(results, "bmw_2026_predictions.csv")
cat("\nSaved to bmw_2026_predictions.csv\n")
