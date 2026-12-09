"""
Helpers the report notebook uses to load results and compute statistics.
"""
import glob
import json
import os

import numpy as np
import pandas as pd

SETUPS = ["dqn_pixels", "double_pixels", "dqn_ram", "double_ram"]
LABELS = {
    "dqn_pixels": "DQN, pixels",
    "double_pixels": "Double DQN, pixels",
    "dqn_ram": "DQN, RAM",
    "double_ram": "Double DQN, RAM",
}
# color = what the agent sees, line style = algorithm (so identity never depends on color alone)
COLORS = {"pixels": "#257de0", "ram": "#f47230"}
LINESTYLES = {"dqn": "-", "double": "--"}
MARKERS = {"dqn": "o", "double": "s"}
TEXT = "#191919"
TEXT_2 = "#666666"
GRID = "#e6e6e6"


def load_runs(results_dir="results"):
    """
    Read every finished run. Returns a list of dicts with the run's summary, its
    training games, its checkpoints and (if evaluated) its 100 test games.
    """
    runs = []
    for summary_path in sorted(glob.glob(os.path.join(results_dir, "*", "summary.json"))):
        run_dir = os.path.dirname(summary_path)
        with open(summary_path) as f:
            summary = json.load(f)
        run = {
            "name": summary["run"],
            "algo": summary["settings"]["algo"],
            "obs": summary["settings"]["obs"],
            "seed": summary["settings"]["seed"],
            "lr": summary["settings"]["lr"],
            "tag": summary["settings"]["tag"],
            "frames": summary["frames"],
            "summary": summary,
            "games": pd.read_csv(os.path.join(run_dir, "train_games.csv")),
            "checkpoints": pd.read_csv(os.path.join(run_dir, "checkpoints.csv")),
            "eval": None,
            "eval_games": None,
        }
        eval_path = os.path.join(run_dir, "eval_summary.json")
        if os.path.exists(eval_path):
            with open(eval_path) as f:
                run["eval"] = json.load(f)
            run["eval_games"] = pd.read_csv(os.path.join(run_dir, "eval_games.csv"))
        runs.append(run)
    return runs


def pick(runs, algo=None, obs=None, tag="", lr=None):
    """Select runs by algorithm, observation type, tag ('' = main runs) and learning rate."""
    chosen = []
    for run in runs:
        if algo is not None and run["algo"] != algo:
            continue
        if obs is not None and run["obs"] != obs:
            continue
        if run["tag"] != tag:
            continue
        if lr is not None and abs(run["lr"] - lr) > 1e-12:
            continue
        chosen.append(run)
    return chosen


def hierarchical_bootstrap(per_seed_scores, n_boot=10000, rng_seed=0):
    """
    95% confidence interval for the mean test score of a setup.
    Each bootstrap sample first resamples the seeds (training runs), then the test games
    inside each chosen seed, so the interval includes run-to-run variability.
    per_seed_scores: list of 1-D arrays (one array of game scores per seed).
    """
    rng = np.random.default_rng(rng_seed)
    n_seeds = len(per_seed_scores)
    means = np.zeros(n_boot)
    for b in range(n_boot):
        total = 0.0
        for k in range(n_seeds):
            chosen_seed = per_seed_scores[rng.integers(0, n_seeds)]
            resampled = chosen_seed[rng.integers(0, len(chosen_seed), len(chosen_seed))]
            total = total + resampled.mean()
        means[b] = total / n_seeds
    overall = float(np.mean([s.mean() for s in per_seed_scores]))
    return overall, float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def bootstrap_difference(scores_a, scores_b, n_boot=10000, rng_seed=0):
    """95% CI for mean(A) - mean(B), resampling seeds then games within seeds for each setup."""
    rng = np.random.default_rng(rng_seed)
    diffs = np.zeros(n_boot)
    for b in range(n_boot):
        values = []
        for group in [scores_a, scores_b]:
            total = 0.0
            for k in range(len(group)):
                chosen_seed = group[rng.integers(0, len(group))]
                resampled = chosen_seed[rng.integers(0, len(chosen_seed), len(chosen_seed))]
                total = total + resampled.mean()
            values.append(total / len(group))
        diffs[b] = values[0] - values[1]
    observed = float(np.mean([s.mean() for s in scores_a]) - np.mean([s.mean() for s in scores_b]))
    return observed, float(np.percentile(diffs, 2.5)), float(np.percentile(diffs, 97.5))


def frames_to_threshold(games, threshold, window=20):
    """
    First training frame at which the average score of the last `window` training games
    reaches `threshold`. Returns None if it never does.
    """
    rolling = games["score"].rolling(window).mean()
    for i in range(len(rolling)):
        if not np.isnan(rolling.iloc[i]) and rolling.iloc[i] >= threshold:
            return int(games["frames"].iloc[i])
    return None


def curve_on_grid(runs, x_column, grid):
    """
    Put each run's checkpoint test scores on a common x grid (frames or CPU minutes)
    by linear interpolation, so seeds can be averaged. Returns an array (n_runs, len(grid)).
    Points beyond a run's last checkpoint are NaN.
    """
    rows = []
    for run in runs:
        cp = run["checkpoints"]
        x = cp[x_column].to_numpy(dtype=float)
        y = cp["test_score_mean"].to_numpy(dtype=float)
        x = np.concatenate([[0.0], x])
        y = np.concatenate([[np.nan], y])
        values = np.interp(grid, x[1:], y[1:], left=np.nan, right=np.nan)
        rows.append(values)
    return np.array(rows)
