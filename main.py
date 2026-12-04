#!/usr/bin/env python3
"""Undervisited Radar: rank the next Roblox breakout.

Reads one snapshot ({"snapshot_date": ..., "games": [...]}) from every
*.in file in the input directory and writes {"ranked": [...]} -- at
most 10 eligible game ids, likeliest first -- to the matching *.out
file in the output directory. Python 3.13, standard library only,
deterministic: no network, no clock, no randomness.

The model (fitted on the kit's 12 public practice snapshots; no game
name, creator or id is ever used as a signal -- the hidden games are
different games, so only the numbers carry signal):

  1. Logistic regression over 16 per-game features of the 14 daily
     visit counts plus favorites share, session length, age and total
     visits. It estimates P(game passes 100,000 visits in the next
     30 days). The weights below were fitted on the practice snapshots
     (68 breakouts out of 2,325 eligible games) with an L2-regularised
     IRLS fit; see README.md for the fit and the validation.
  2. Exponential projection: a Theil-Sen fit of log(daily visits + 1)
     against day recovers each game's daily growth rate; the rate is
     shrunk toward 0 when the series is noisy (one-day spikes get
     shrunk hard) and capped, then the next 30 days are projected and
     added to the game's current visits. In practice the breakouts
     grew at a median log-slope of about 0.20/day and their next 30
     days averaged roughly 15x their last week's daily visits, so a
     sustained growth rate is the strongest physical signal.
  3. Ensemble: rank by 0.7 * z(log P) + 0.3 * z(log projected total).
     Either half alone passes far fewer practice snapshots at the
     0.4 bar than the ensemble does in leave-one-snapshot-out tests.
  4. How many picks: k = round(sum of P over eligible games),
     clamped to 1..10. With only 2-3 breakouts a 10-pick list can
     score at most ~0.36 even with the right games on top, because
     the score's denominator grows with the list; with 11-18
     breakouts the full 10 picks are right. The expected count
     adapts the list length to the week's size.
  5. Empty list when the whole platform is dead: if the platform's
     total daily visits are flat or falling (log-slope < 0.010) AND
     the established games' (visits >= 25,000) drift is negative
     (slope < -0.005), nothing breaks out that week -- in practice
     all three no-breakout weeks show exactly this signature, while
     every breakout week shows a rising platform. An empty list
     scores 1 on such a week and any pick scores 0.
"""
import json
import math
import os
import sys
from pathlib import Path

# --- fitted logistic constants (16 features; see README.md) ---
FEATURE_NAMES = [
    "log_last7", "log_last3", "log_last1", "slope14", "slope7",
    "slope4", "r2", "resid", "log_spike", "zeros", "fav_share",
    "session20", "log_age", "log_visits", "accel", "last7_over_first7",
]
# Fitted on the 12 practice snapshots (2,325 eligible games, 68
# breakouts) by an L2-regularised IRLS logistic fit (ridge 3.0).
# Tuned by leave-one-snapshot-out: ridge 3.0 and ensemble weight 0.7
# gave the best mean practice score (0.608) and 11/12 passes at the
# 0.2 bar, 9/12 at 0.4, 5/12 at 0.6.
MEAN = [4.624823, 4.712229, 4.727516, 0.123526, 0.179148, 0.196782,
        0.409214, 0.580957, 1.579154, 2.068387, 0.052467, 0.694935,
        3.572775, 8.059432, 79.31866, 47.610795]
STD = [1.50224, 1.546112, 1.571009, 0.204319, 0.414739, 0.622788,
       0.299962, 0.628354, 1.525787, 4.02776, 0.029847, 0.387407,
       1.581743, 1.316321, 272.757803, 170.966605]
WEIGHTS = [-0.054607, 0.296506, 1.185939, 0.663788, 0.220159, 0.324602,
           0.275571, -1.348571, -0.307243, 0.309756, 0.302432, 0.213525,
           -0.306141, -0.140782, 0.314383, -0.552809]
INTERCEPT = -4.451999

ENSEMBLE_LOG_W = 0.7   # ensemble weight on the logistic score
DEAD_PLATFORM = 0.010  # platform log-slope below this: dead week
DEAD_ESTABLISHED = -0.005  # established-games slope below this: dead week
GROWTH_CAP = 0.20      # daily growth rate cap for the projection


def _ols_log(values, lo, hi):
    """OLS slope, R^2 and residual sd of log(v + 1) over values[lo:hi]."""
    xs = list(range(lo, hi))
    ys = [math.log(v + 1.0) for v in values[lo:hi]]
    n = len(xs)
    if n < 2:
        return 0.0, 0.0, 0.0
    mean_x = sum(xs) / n
    mean_y = sum(ys) / n
    denom = sum((x - mean_x) ** 2 for x in xs)
    if denom == 0:
        return 0.0, 0.0, 0.0
    slope = sum((x - mean_x) * (y - mean_y) for x, y in zip(xs, ys)) / denom
    fitted = [mean_y + slope * (x - mean_x) for x in xs]
    ss_res = sum((y - p) ** 2 for y, p in zip(ys, fitted))
    ss_tot = sum((y - mean_y) ** 2 for y in ys)
    r2 = 1.0 - ss_res / ss_tot if ss_tot > 0 else 0.0
    return slope, r2, math.sqrt(ss_res / n)


def _robust_log_slope(values):
    """Theil-Sen slope of log(v + 1) and the last-day log level."""
    pts = [(i, math.log(v + 1.0)) for i, v in enumerate(values) if v > 0]
    if len(pts) < 2:
        return 0.0, 0.0
    slopes = []
    for a in range(len(pts)):
        for b in range(a + 1, len(pts)):
            slopes.append((pts[b][1] - pts[a][1]) / (pts[b][0] - pts[a][0]))
    slopes.sort()
    return slopes[len(slopes) // 2], pts[-1][1]


def _features(game):
    """The 16 logistic features, in FEATURE_NAMES order."""
    daily = [float(v) for v in (game.get("daily_visits") or [])] or [0.0]
    n = len(daily)
    mean_last7 = sum(daily[-7:]) / min(7, n)
    mean_last3 = sum(daily[-3:]) / min(3, n)
    mean_first7 = sum(daily[:7]) / min(7, n)
    slope14, r2, resid = _ols_log(daily, 0, n)
    slope7, _, _ = _ols_log(daily, max(0, n - 7), n)
    slope4, _, _ = _ols_log(daily, max(0, n - 4), n)
    tail = sorted(daily[-7:])
    median_tail = tail[len(tail) // 2] if tail else 0.0
    spike = max(daily) / max(1.0, median_tail)
    zeros = float(sum(1 for v in daily if v == 0))
    visits = max(1, int(game.get("visits") or 0))
    fav_share = float(game.get("favorites") or 0) / visits
    session = float(game.get("avg_session_min") or 0.0)
    age = max(1, int(game.get("days_since_release") or 1))
    return [
        math.log1p(mean_last7),
        math.log1p(mean_last3),
        math.log1p(daily[-1]),
        slope14, slope7, slope4, r2, resid,
        math.log1p(spike),
        zeros,
        fav_share,
        session / 20.0,
        math.log(age),
        math.log(visits),
        (mean_last3 - mean_first7) / max(1.0, mean_first7),
        mean_last7 / max(1.0, mean_first7),
    ]


def _sigmoid(z):
    if z >= 0:
        return 1.0 / (1.0 + math.exp(-z))
    e = math.exp(z)
    return e / (1.0 + e)


def _breakout_prob(feat):
    z = INTERCEPT
    for f, mu, sd, w in zip(feat, MEAN, STD, WEIGHTS):
        z += w * (f - mu) / sd
    return _sigmoid(z)


def _projected_total(game):
    """Current visits + projected next-30-days visits, at a
    noise-shrunk, capped exponential growth rate."""
    daily = [float(v) for v in (game.get("daily_visits") or [])]
    if not daily:
        return float(game.get("visits") or 0)
    rate, level = _robust_log_slope(daily)
    pts = [(i, math.log(v + 1.0)) for i, v in enumerate(daily) if v > 0]
    if len(pts) >= 4:
        last_i, last_y = pts[-1]
        res = [y - (last_y + rate * (x - last_i)) for x, y in pts]
        spread = math.sqrt(sum(r * r for r in res) / len(res))
        shrink = 1.0 / (1.0 + (spread / 0.25) ** 2)
    else:
        shrink = 0.5
    rate = min(max(rate * shrink, -0.1), GROWTH_CAP)
    level = math.exp(level)
    total = 0.0
    for t in range(1, 31):
        total += level * math.exp(rate * t)
    return float(game.get("visits") or 0) + total


def _trend(series):
    """Log-slope of a total-visits-per-day series."""
    xs = list(range(len(series)))
    ys = [math.log(v + 1.0) for v in series]
    n = len(xs)
    if n < 2:
        return 0.0
    mean_x = sum(xs) / n
    mean_y = sum(ys) / n
    denom = sum((x - mean_x) ** 2 for x in xs)
    if denom == 0:
        return 0.0
    return sum((x - mean_x) * (y - mean_y) for x, y in zip(xs, ys)) / denom


def rank_snapshot(snapshot):
    """Ranked pick list for one snapshot (empty list = dead week)."""
    games = snapshot.get("games") or []
    if not games:
        return []
    n_days = max((len(g.get("daily_visits") or []) for g in games), default=0)
    total = [0.0] * n_days
    established = [0.0] * n_days
    for g in games:
        for i, v in enumerate(g.get("daily_visits") or []):
            total[i] += v
            if (g.get("visits") or 0) >= 25000:
                established[i] += v
    if _trend(total) < DEAD_PLATFORM and _trend(established) < DEAD_ESTABLISHED:
        return []  # dead week: nothing breaks out; empty scores 1

    eligible = [g for g in games
                if (g.get("visits") or 0) < 25000 and g.get("id")]
    if not eligible:
        return []
    probs = [_breakout_prob(_features(g)) for g in eligible]
    projs = [_projected_total(g) for g in eligible]

    def zscore(vals):
        m = sum(vals) / len(vals)
        var = sum((v - m) ** 2 for v in vals) / len(vals)
        s = math.sqrt(var) or 1.0
        return [(v - m) / s for v in vals]

    z_log = zscore([math.log(max(p, 1e-9)) for p in probs])
    z_proj = zscore([math.log(max(t, 1.0)) for t in projs])
    order = sorted(
        range(len(eligible)),
        key=lambda i: -(ENSEMBLE_LOG_W * z_log[i]
                        + (1.0 - ENSEMBLE_LOG_W) * z_proj[i]),
    )
    k = int(round(sum(probs)))
    k = max(1, min(10, k))
    return [str(eligible[i].get("id")) for i in order[:k]]


def main(argv):
    # Input dir: argv[1], or MAKEFUN_INPUT_DIR, or /input. Output dir:
    # argv[2], or MAKEFUN_OUTPUT_DIR, or /output. Every *.in file in
    # the input dir is answered with a matching *.out file, so the
    # program works whether the grader mounts one case or several.
    in_dir = Path(argv[1]) if len(argv) > 1 else Path(
        os.environ.get("MAKEFUN_INPUT_DIR", "/input"))
    out_dir = Path(argv[2]) if len(argv) > 2 else Path(
        os.environ.get("MAKEFUN_OUTPUT_DIR", "/output"))
    out_dir.mkdir(parents=True, exist_ok=True)
    inputs = sorted(in_dir.glob("*.in"))
    if not inputs and in_dir.is_file():
        inputs = [in_dir]
    for in_path in inputs:
        snapshot = json.loads(in_path.read_text(encoding="utf-8"))
        picks = rank_snapshot(snapshot)
        out_path = out_dir / (in_path.stem + ".out")
        out_path.write_text(
            json.dumps({"ranked": picks}) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main(argv=sys.argv))
