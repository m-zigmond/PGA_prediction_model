# ============================================================
# PGA Tour Prediction Project - Feature Building Pipeline
# ============================================================
# What this script does:
#   1. Loads your Kaggle PGA Tour dataset (2015-2022)
#   2. Loads the course characteristics table (25 courses we researched)
#   3. Joins course characteristics onto every player-tournament row
#   4. Builds rolling player form stats (SG categories, made-cut rate,
#      top-10 rate) using ONLY data before each tournament's date,
#      to avoid leaking future info into the prediction
#   5. Adds course-fit features (how each player performs specifically
#      on "long" courses vs. overall)
#   6. Saves one clean CSV: pga_training_table.csv
#
# Fill in the file path in step 1, then run the whole script.
# ============================================================

library(dplyr)
library(readr)
library(lubridate)
library(zoo)     # for rolling averages

# ------------------------------------------------------------
# STEP 1: Load your data
# ------------------------------------------------------------
# Change this to wherever you saved the Kaggle CSV
kaggle_path <- "pga_tour_data.csv"   # <-- EDIT THIS
course_path <- "course_characteristics.csv"

raw <- read_csv(kaggle_path, show_col_types = FALSE)
course_chars <- read_csv(course_path, show_col_types = FALSE)

# ------------------------------------------------------------
# STEP 2: Basic cleaning
# ------------------------------------------------------------
raw <- raw %>%
  mutate(
    date = as.Date(date),
    made_cut = as.integer(made_cut),
    top10 = ifelse(!is.na(pos) & pos <= 10, 1, 0)
  ) %>%
  arrange(player, date)

# ------------------------------------------------------------
# STEP 2b: De-duplicate (data quality issue in the raw Kaggle file)
# ------------------------------------------------------------
# A small number of (player, date) pairs appear twice in the raw
# data with different stroke-gained numbers for the same
# tournament - almost certainly a scrape/merge artifact upstream,
# not a real doubleheader (nobody plays two tournaments same day).
# Left alone, these duplicate rows (a) silently double-weight those
# player-tournaments during training, and (b) cause a many-to-many
# blowup in the Step 5 course-fit join below. Keep one row per
# (player, date), arbitrarily but deterministically the first after
# sorting - with only ~21 affected combos out of 36,864 rows
# (~0.06%), which row we keep has negligible effect either way.
n_before <- nrow(raw)
raw <- raw %>% distinct(player, date, .keep_all = TRUE)
cat("Removed", n_before - nrow(raw), "duplicate (player, date) rows from raw data\n")

# ------------------------------------------------------------
# STEP 3: Join course characteristics
# ------------------------------------------------------------
df <- raw %>%
  left_join(course_chars, by = "course")

# Rows with no match (courses outside our top-25) will have NA
# characteristics - that's expected and fine for now.
unmatched_courses <- df %>%
  filter(is.na(length_bucket)) %>%
  distinct(course)
cat("Courses without characteristics data:", nrow(unmatched_courses), "\n")

# ------------------------------------------------------------
# STEP 4: Rolling player form features (NO LEAKAGE)
# ------------------------------------------------------------
# For each player, compute rolling averages over their PRIOR
# 6 tournaments (~24 rounds), using only rows before the current
# tournament's date. We do this with a lag + rollapply so the
# current tournament's own result is never included in its
# own feature.

window_size <- 6  # trailing tournaments

df <- df %>%
  group_by(player) %>%
  arrange(date, .by_group = TRUE) %>%
  mutate(
    sg_ott_recent   = lag(rollapplyr(sg_ott,   width = window_size, FUN = mean, na.rm = TRUE, fill = NA, partial = TRUE)),
    sg_app_recent   = lag(rollapplyr(sg_app,   width = window_size, FUN = mean, na.rm = TRUE, fill = NA, partial = TRUE)),
    sg_arg_recent   = lag(rollapplyr(sg_arg,   width = window_size, FUN = mean, na.rm = TRUE, fill = NA, partial = TRUE)),
    sg_putt_recent  = lag(rollapplyr(sg_putt,  width = window_size, FUN = mean, na.rm = TRUE, fill = NA, partial = TRUE)),
    sg_total_recent = lag(rollapplyr(sg_total, width = window_size, FUN = mean, na.rm = TRUE, fill = NA, partial = TRUE)),
    made_cut_rate   = lag(rollapplyr(made_cut, width = window_size, FUN = mean, na.rm = TRUE, fill = NA, partial = TRUE)),
    top10_rate      = lag(rollapplyr(top10,    width = window_size, FUN = mean, na.rm = TRUE, fill = NA, partial = TRUE))
  ) %>%
  ungroup()

# ------------------------------------------------------------
# STEP 4b: Recency-weighted (exponential) rolling stats
# ------------------------------------------------------------
# Same trailing-6-tournament window as Step 4, but instead of a
# flat mean, recent tournaments count more than older ones.
# Half-life of 2 tournaments: a result 2 tournaments back gets
# half the weight of the most recent one, 4 back gets a quarter, etc.
# rollapplyr hands FUN the window in chronological order (oldest
# first, most recent last), so weights must increase toward the
# END of the vector to weight recency correctly.

half_life <- 2
decay <- 0.5^(1 / half_life)

ewm_mean <- function(x) {
  n <- length(x)
  weights <- decay^((n - 1):0)   # oldest gets smallest weight, newest gets weight 1
  ok <- !is.na(x)
  if (sum(ok) == 0) return(NA_real_)
  weighted.mean(x[ok], weights[ok])
}

df <- df %>%
  group_by(player) %>%
  arrange(date, .by_group = TRUE) %>%
  mutate(
    sg_ott_ewm   = lag(rollapplyr(sg_ott,   width = window_size, FUN = ewm_mean, fill = NA, partial = TRUE)),
    sg_app_ewm   = lag(rollapplyr(sg_app,   width = window_size, FUN = ewm_mean, fill = NA, partial = TRUE)),
    sg_arg_ewm   = lag(rollapplyr(sg_arg,   width = window_size, FUN = ewm_mean, fill = NA, partial = TRUE)),
    sg_putt_ewm  = lag(rollapplyr(sg_putt,  width = window_size, FUN = ewm_mean, fill = NA, partial = TRUE)),
    sg_total_ewm = lag(rollapplyr(sg_total, width = window_size, FUN = ewm_mean, fill = NA, partial = TRUE)),
    made_cut_ewm = lag(rollapplyr(made_cut, width = window_size, FUN = ewm_mean, fill = NA, partial = TRUE)),
    top10_ewm    = lag(rollapplyr(top10,    width = window_size, FUN = ewm_mean, fill = NA, partial = TRUE))
  ) %>%
  ungroup()

# ------------------------------------------------------------
# STEP 4c: Consistency / variance features
# ------------------------------------------------------------
# A player averaging the same sg_total every week is a different
# bet than one who swings between great and terrible - the mean
# alone can't tell them apart. sg_total_sd captures how volatile
# each player's game has been over their trailing 6 tournaments
# (lower = more consistent). Needs at least 2 non-NA values in the
# window to compute a real sd; sd() returns NA otherwise, which
# rollapplyr's partial=TRUE handles fine (fewer than 2 points early
# in a player's career just stays NA, same as the other features).

sd_safe <- function(x) {
  x <- x[!is.na(x)]
  if (length(x) < 2) return(NA_real_)
  sd(x)
}

df <- df %>%
  group_by(player) %>%
  arrange(date, .by_group = TRUE) %>%
  mutate(
    sg_total_sd = lag(rollapplyr(sg_total, width = window_size, FUN = sd_safe, fill = NA, partial = TRUE))
  ) %>%
  ungroup()

# ------------------------------------------------------------
# STEP 5: Course-fit features
# ------------------------------------------------------------
# For each player, compute their historical average SG:OTT and
# SG:Total specifically at "long" bucket courses (Bellerive's
# profile), using only rows strictly before the current tournament.

long_course_history <- df %>%
  filter(length_bucket == "long") %>%
  select(player, date, sg_ott, sg_total)

compute_long_course_avg <- function(player_name, current_date) {
  hist <- long_course_history %>%
    filter(player == player_name, date < current_date)
  if (nrow(hist) == 0) {
    return(c(sg_ott_long = NA, sg_total_long = NA, n_long_events = 0))
  }
  c(
    sg_ott_long   = mean(hist$sg_ott, na.rm = TRUE),
    sg_total_long = mean(hist$sg_total, na.rm = TRUE),
    n_long_events = nrow(hist)
  )
}

# NOTE: the row-by-row version above is easy to read but slow on
# 36k+ rows. Faster vectorized version using dplyr grouping:
long_stats <- df %>%
  filter(length_bucket == "long") %>%
  arrange(player, date) %>%
  group_by(player) %>%
  mutate(
    sg_ott_long_running   = lag(cummean(replace(sg_ott, is.na(sg_ott), 0))),
    sg_total_long_running = lag(cummean(replace(sg_total, is.na(sg_total), 0))),
    n_long_events_running = lag(row_number())
  ) %>%
  ungroup() %>%
  select(player, date, sg_ott_long_running, sg_total_long_running, n_long_events_running)

df <- df %>%
  left_join(long_stats, by = c("player", "date"))

# Forward-fill each player's long-course stats onto their
# non-long-course rows too, so every row has a "how do they play
# on long courses" feature even if this week isn't a long course.
df <- df %>%
  arrange(player, date) %>%
  group_by(player) %>%
  tidyr::fill(sg_ott_long_running, sg_total_long_running, n_long_events_running, .direction = "down") %>%
  ungroup()

# ------------------------------------------------------------
# STEP 6: Save the final training table
# ------------------------------------------------------------
write_csv(df, "pga_training_table.csv")

cat("\nDone. Final table has", nrow(df), "rows and", ncol(df), "columns.\n")
cat("Saved to pga_training_table.csv\n")
cat("\nColumns:\n")
print(names(df))

# 1. How many rows got matched to a course in our top-25 list?
sum(!is.na(df$length_bucket))
nrow(df)

# 2. Spot-check the rolling stats aren't leaking future data
df %>% filter(player == "Tiger Woods") %>% 
  select(date, sg_total, sg_total_recent) %>% 
  arrange(date) %>% 
  head(10)


# 3. Check the long-course fit feature has reasonable coverage
sum(!is.na(df$sg_ott_long_running))
summary(df$sg_ott_long_running)


# Spot-check a few matched rows look sensible
df %>%
  filter(!is.na(length_bucket)) %>%
  select(player, course, par, yardage, length_bucket, difficulty_tier) %>%
  head(5)
