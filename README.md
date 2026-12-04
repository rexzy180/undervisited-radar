[![make.fun](https://make.fun/badge.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)
[![rank](https://make.fun/rank/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)
[![reward](https://make.fun/reward/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)

# Undervisited Radar

Entry for the make.fun bounty
[Undervisited Radar: Rank the Next Roblox Breakout](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)
($500). `main.py` reads one snapshot per `*.in` file and writes a
ranked list of at most 10 eligible game ids (under 25,000 total visits)
expected to pass 100,000 visits within the next 30 days.

## How to run

```sh
python3 main.py <input-dir> <output-dir>
# or with env vars, as the grader does:
MAKEFUN_INPUT_DIR=/input MAKEFUN_OUTPUT_DIR=/output python3 main.py
```

Python 3.13, standard library only, deterministic (no network, no
clock, no randomness). Every `*.in` file in the input directory is
answered with a matching `*.out` file holding `{"ranked": [...]}`.

## The model

Two independent views of the same question, combined:

1. **Logistic regression, 16 features per game.** The features are
   the last-7, last-3 and last-day levels (log), the log-slopes of
   daily visits over 14, 7 and 4 days, the R² and residual spread of
   the 14-day log fit, the spike ratio (max day over the median of
   the last 7), the number of zero days, the favorites share
   (`favorites / visits`), the session length, the log age, the log
   total visits, and two momentum ratios (last-3 vs first-7 mean,
   last-7 vs first-7 mean). Weights were fitted on the kit's 12
   practice snapshots (2,325 eligible games, 68 breakouts) with an
   L2-regularised IRLS fit (ridge 3.0); the fitted constants live in
   `main.py`. No game name, creator or id is ever used as a signal --
   the hidden games are different games, so only the numbers carry
   signal. Strongest signals: the last-day level, low residual noise,
   a sustained log-slope, the favorites share and session length, and
   young age.
2. **Exponential projection.** A Theil–Sen fit of `log(daily + 1)`
   recovers each game's daily growth rate; the rate is shrunk toward
   0 when the series is noisy (one-day spikes get shrunk hard) and
   capped at 0.20/day, then 30 days are projected and added to the
   game's current visits. In practice the breakouts grew at a median
   log-slope of about 0.20/day and their next 30 days averaged
   roughly 15× their last week's daily visits.
3. **Ensemble.** Rank by `0.7 * z(log P) + 0.3 * z(log projected
   total)`.
4. **How many picks.** `k = round(sum of P over eligible games)`,
   clamped to 1..10. With only 2–3 breakouts a 10-pick list can score
   at most ~0.36 even with the right games on top, because the score's
   denominator grows with the list; with 11–18 breakouts the full 10
   picks are right. The expected count adapts the list to the week.
5. **Empty list on a dead week.** If the platform's total daily
   visits are flat or falling (log-slope < 0.010) AND the established
   games' (visits ≥ 25,000) drift is negative (slope < −0.005),
   nothing breaks out that week -- all three no-breakout practice
   weeks show exactly this signature, while every breakout week shows
   a rising platform. An empty list scores 1 on such a week and any
   pick scores 0.

## Calibration on practice

Leave-one-snapshot-out (each snapshot held out, model re-fitted on
the other 11, scored with the kit's own checker at the kit's bars):

| ridge | ensemble log weight | mean score | pass @0.2 | pass @0.4 | pass @0.6 |
|------:|--------------------:|-----------:|----------:|----------:|----------:|
| 1.0 | 0.7 | 0.606 | 11/12 | 8/12 | 4/12 |
| 3.0 | 0.5 | 0.585 | 10/12 | 10/12 | 4/12 |
| **3.0** | **0.7** | **0.608** | **11/12** | **9/12** | **5/12** |
| 5.0 | 0.7 | 0.581 | 11/12 | 8/12 | 4/12 |
| 10.0 | 0.7 | 0.578 | 11/12 | 8/12 | 4/12 |

The shipped model is ridge 3.0, ensemble weight 0.7 (best mean score,
best @0.6 count). On the full practice set with the shipped constants
the entry scores 76/100 dev points (10 of 13 cases at the dev bar,
including the brief example at 1.000; pass counts @0.2=11, @0.4=9,
@0.6=4 across the 12 practice snapshots). The three failures are
quiet weeks with only 2–3 breakouts, where every breakout must sit in
the top ~3 picks; a few games there are flat at the snapshot and only
start rising inside the 30 days, which nothing in the snapshot shows
(the rules say so). The leave-one-snapshot-out numbers above are the
honest estimate for unseen weeks, and the shipped constants were
chosen on those, not on the in-sample scores.

Runtime is about 0.02–0.03 s per case (cap 2 s), and two runs are
byte-identical.
