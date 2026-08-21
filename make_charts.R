# ==============================================================
# Charts for the writeup (README/FINDINGS). Nothing fancy - just
# clean ggplot2 bar charts pulled from the actual model results
# already produced by bmw_predict.R, the improvement scripts, and
# score_2026_field.R. Saved to charts/ as PNGs.
# ==============================================================

library(dplyr); library(readr); library(ggplot2); library(xgboost)

theme_set(
  theme_minimal(base_size = 13) +
    theme(
      panel.grid.minor = element_blank(),
      panel.grid.major.y = element_blank(),
      plot.title = element_text(face = "bold", size = 15),
      plot.subtitle = element_text(color = "grey40", size = 11),
      axis.title = element_text(size = 11),
      plot.margin = margin(15, 20, 15, 15)
    )
)

navy <- "#2c4a52"
gold <- "#c9962c"
grey <- "#9aa5a3"
red  <- "#b5563f"

# ------------------------------------------------------------
# CHART 1: the journey - AUC across each stage of the project
# ------------------------------------------------------------
journey <- tibble(
  stage = factor(c("Logistic\nregression\n(baseline)", "XGBoost\n(untuned)", "XGBoost\n(tuned)",
                    "+ recency\nweighting", "+ consistency\nfeature", "Target switched\nto top-10"),
                  levels = c("Logistic\nregression\n(baseline)", "XGBoost\n(untuned)", "XGBoost\n(tuned)",
                             "+ recency\nweighting", "+ consistency\nfeature", "Target switched\nto top-10")),
  auc = c(NA, 0.611, 0.615, 0.614, 0.613, 0.698),
  note = c("59.7% accuracy\n(no AUC computed)", "made cut", "made cut", "made cut (didn't help)",
           "made cut (didn't help)", "top-10 finish")
)

p1 <- journey %>% filter(!is.na(auc)) %>%
  ggplot(aes(stage, auc)) +
  geom_col(aes(fill = stage == "Target switched\nto top-10"), width = 0.62, show.legend = FALSE) +
  geom_hline(yintercept = 0.5, linetype = "dashed", color = grey) +
  geom_text(aes(label = sprintf("%.3f", auc)), vjust = -0.6, size = 4.2, fontface = "bold", color = "grey20") +
  scale_fill_manual(values = c(`FALSE` = navy, `TRUE` = gold)) +
  scale_y_continuous(limits = c(0, 0.78), expand = expansion(mult = c(0, 0.05))) +
  labs(title = "Most of the model's improvement came from the target, not the tuning",
       subtitle = "AUC on the 2021-2022 holdout at each stage (dashed line = random guessing)",
       x = NULL, y = "AUC") +
  theme(axis.text.x = element_text(size = 10))

ggsave("charts/01_project_journey.png", p1, width = 9, height = 5.2, dpi = 200, bg = "white")

# ------------------------------------------------------------
# CHART 2: feature importance for the final top10 model
# ------------------------------------------------------------
df <- read_csv("pga_training_table.csv", show_col_types = FALSE)
model_df <- df %>%
  filter(!is.na(top10), !is.na(length_bucket)) %>%
  mutate(length_bucket = factor(length_bucket, levels = c("short","medium","long")),
         difficulty_tier = factor(difficulty_tier, levels = c("easy","medium","hard")))

feature_cols <- c("sg_ott_recent", "sg_app_recent", "sg_arg_recent", "sg_putt_recent",
                   "made_cut_rate", "top10_rate", "length_bucket", "difficulty_tier",
                   "sg_ott_long_running")
prep <- function(data) {
  data %>% mutate(length_bucket = as.numeric(length_bucket), difficulty_tier = as.numeric(difficulty_tier)) %>%
    select(all_of(feature_cols)) %>% as.matrix()
}
dtrain <- xgb.DMatrix(data = prep(model_df), label = model_df$top10, missing = NA)
final_model <- xgboost(data = dtrain, objective = "binary:logistic", eval_metric = "logloss",
                        nrounds = 200, max_depth = 3, eta = 0.05, min_child_weight = 1, subsample = 0.85, verbose = 0)
imp <- xgb.importance(model = final_model)

nice_names <- c(
  sg_ott_recent = "Recent SG: Off-the-tee", sg_app_recent = "Recent SG: Approach",
  sg_arg_recent = "Recent SG: Around green", sg_putt_recent = "Recent SG: Putting",
  made_cut_rate = "Made-cut rate (trailing 6)", top10_rate = "Top-10 rate (trailing 6)",
  length_bucket = "Course length bucket", difficulty_tier = "Course difficulty tier",
  sg_ott_long_running = "Historical SG:OTT on long courses (course-fit)"
)
imp$label <- nice_names[imp$Feature]

p2 <- imp %>%
  mutate(label = factor(label, levels = rev(label))) %>%
  ggplot(aes(label, Gain)) +
  geom_col(fill = navy, width = 0.65) +
  coord_flip() +
  scale_y_continuous(labels = scales::percent, expand = expansion(mult = c(0, 0.08))) +
  labs(title = "What actually drives the top-10 prediction",
       subtitle = "XGBoost feature importance (Gain) - the custom\ncourse-fit feature holds its own against real stats",
       x = NULL, y = "Share of model's predictive gain") +
  theme(axis.text.y = element_text(size = 10.5))

ggsave("charts/02_feature_importance.png", p2, width = 9.5, height = 5.4, dpi = 200, bg = "white")

# ------------------------------------------------------------
# CHART 3: BMW Championship backtest, by real edition
# ------------------------------------------------------------
backtest <- tibble(
  year = c(2015, 2016, 2017, 2018, 2019, 2020, 2021),
  course = c("Conway Farms", "Crooked Stick", "Conway Farms", "Aronimink", "Medinah", "Olympia Fields", "Caves Valley"),
  auc = c(0.594, 0.645, 0.801, 0.824, 0.753, 0.524, 0.763)
)

p3 <- backtest %>%
  mutate(label = paste0(year, "\n", course)) %>%
  ggplot(aes(reorder(label, year), auc)) +
  geom_col(aes(fill = year == 2020), width = 0.62, show.legend = FALSE) +
  geom_hline(yintercept = 0.5, linetype = "dashed", color = grey) +
  geom_text(aes(label = sprintf("%.2f", auc)), vjust = -0.6, size = 4, fontface = "bold", color = "grey20") +
  scale_fill_manual(values = c(`FALSE` = navy, `TRUE` = red)) +
  scale_y_continuous(limits = c(0, 0.92), expand = expansion(mult = c(0, 0.05))) +
  labs(title = "Backtesting on 7 real BMW Championships (2015-2021)",
       subtitle = "Each year scored using only data from before that tournament - 2020 (red) stands out, plausibly a COVID-season effect",
       x = NULL, y = "AUC") +
  theme(axis.text.x = element_text(size = 9.5))

ggsave("charts/03_bmw_backtest.png", p3, width = 9, height = 5.2, dpi = 200, bg = "white")

# ------------------------------------------------------------
# CHART 4: 2026 field predictions, top 15
# ------------------------------------------------------------
preds <- read_csv("bmw_2026_predictions.csv", show_col_types = FALSE)

p4 <- preds %>%
  slice_head(n = 15) %>%
  mutate(player = factor(player, levels = rev(player))) %>%
  ggplot(aes(player, pred_top10_prob)) +
  geom_col(aes(fill = as.numeric(player) > 5), width = 0.65, show.legend = FALSE) +
  coord_flip() +
  geom_text(aes(label = scales::percent(pred_top10_prob, accuracy = 0.1)), hjust = -0.15, size = 3.6, color = "grey20") +
  scale_fill_manual(values = c(`FALSE` = gold, `TRUE` = navy)) +
  scale_y_continuous(labels = scales::percent, limits = c(0, 0.53), expand = expansion(mult = c(0, 0.12))) +
  labs(title = "Model's top 15 picks for the 2026 BMW Championship",
       subtitle = "Predicted probability of a top-10 finish at Bellerive Country Club",
       x = NULL, y = "Predicted probability of top-10 finish") +
  theme(axis.text.y = element_text(size = 10.5))

ggsave("charts/04_2026_field_predictions.png", p4, width = 8.5, height = 6, dpi = 200, bg = "white")

# ------------------------------------------------------------
# CHART 5: final model comparison on the top10 target
# (Improvements 7, 9, 10)
# ------------------------------------------------------------
final_compare <- tibble(
  model = factor(c("XGBoost\n(tuned)", "XGBoost +\ninteractions", "glm\n(plain)", "LASSO\n(glmnet)", "Ensemble\n(glm+XGBoost)"),
                 levels = c("XGBoost\n(tuned)", "XGBoost +\ninteractions", "glm\n(plain)", "LASSO\n(glmnet)", "Ensemble\n(glm+XGBoost)")),
  auc = c(0.6964, 0.6955, 0.7022, 0.7020, 0.7008)
)

p5 <- final_compare %>%
  ggplot(aes(model, auc)) +
  geom_col(aes(fill = model == "glm\n(plain)"), width = 0.6, show.legend = FALSE) +
  geom_hline(yintercept = 0.5, linetype = "dashed", color = grey) +
  geom_text(aes(label = sprintf("%.4f", auc)), vjust = -0.6, size = 4, fontface = "bold", color = "grey20") +
  scale_fill_manual(values = c(`FALSE` = navy, `TRUE` = gold)) +
  scale_y_continuous(limits = c(0, 0.82), expand = expansion(mult = c(0, 0.05))) +
  labs(title = "The simplest model won, again",
       subtitle = "AUC on the top-10 target - plain logistic regression edged out every fancier version",
       x = NULL, y = "AUC") +
  theme(axis.text.x = element_text(size = 10))

ggsave("charts/05_final_model_comparison.png", p5, width = 9, height = 5.2, dpi = 200, bg = "white")

# ------------------------------------------------------------
# CHART 6: glm vs XGBoost agreement on the 2026 field
# ------------------------------------------------------------
glm_preds <- read_csv("bmw_2026_predictions_glm.csv", show_col_types = FALSE)
xgb_preds <- read_csv("bmw_2026_predictions.csv", show_col_types = FALSE) %>%
  select(player, pred_top10_prob)

compare_df <- glm_preds %>%
  left_join(xgb_preds, by = "player") %>%
  slice_max(order_by = pmax(pred_top10_prob_glm, pred_top10_prob), n = 12)

p6 <- compare_df %>%
  ggplot(aes(pred_top10_prob, pred_top10_prob_glm)) +
  geom_abline(slope = 1, intercept = 0, linetype = "dashed", color = grey) +
  geom_point(size = 3.2, color = navy) +
  geom_text(aes(label = player), size = 3.6, color = "grey20", hjust = -0.08, vjust = -0.4, check_overlap = TRUE) +
  scale_x_continuous(labels = scales::percent, limits = c(0.05, 0.58)) +
  scale_y_continuous(labels = scales::percent, limits = c(0.05, 0.42)) +
  labs(title = "Two models, mostly the same read - but not the same #1",
       subtitle = "Top-10 probability: XGBoost (x-axis) vs. plain glm (y-axis) for the 2026 field",
       x = "XGBoost predicted probability", y = "glm predicted probability")

ggsave("charts/06_glm_vs_xgboost.png", p6, width = 9.5, height = 6.5, dpi = 200, bg = "white")

cat("All 6 charts saved to charts/\n")
