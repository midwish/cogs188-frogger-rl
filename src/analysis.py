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


def resample_mean(per_seed_scores, rng):
    """
    One bootstrap sample: pick training runs (seeds) at random with replacement, then pick
    test games at random with replacement inside each chosen run, and return the average.
    """
    n_seeds = len(per_seed_scores)
    total = 0.0
    for k in range(n_seeds):
        seed_index = rng.integers(0, n_seeds)
        games = per_seed_scores[seed_index]
        n_games = len(games)
        game_indexes = rng.integers(0, n_games, n_games)
        resampled_games = games[game_indexes]
        total = total + resampled_games.mean()
    return total / n_seeds


def mean_of_seeds(per_seed_scores):
    """Average test score of a setup: the mean of each seed's mean score."""
    total = 0.0
    for games in per_seed_scores:
        total = total + games.mean()
    return total / len(per_seed_scores)


def hierarchical_bootstrap(per_seed_scores, n_boot=10000, rng_seed=0):
    """
    95% confidence interval for the mean test score of a setup.
    Each bootstrap sample first resamples the seeds (training runs), then the test games
    inside each chosen seed, so the interval includes run-to-run variability.
    per_seed_scores: list of 1-D arrays (one array of game scores per seed).
    """
    rng = np.random.default_rng(rng_seed)
    sample_means = []
    for b in range(n_boot):
        sample_means.append(resample_mean(per_seed_scores, rng))
    overall = mean_of_seeds(per_seed_scores)
    low = np.percentile(sample_means, 2.5)
    high = np.percentile(sample_means, 97.5)
    return float(overall), float(low), float(high)


def bootstrap_difference(scores_a, scores_b, n_boot=10000, rng_seed=0):
    """95% CI for mean(A) - mean(B), resampling seeds then games within seeds for each setup."""
    rng = np.random.default_rng(rng_seed)
    differences = []
    for b in range(n_boot):
        mean_a = resample_mean(scores_a, rng)
        mean_b = resample_mean(scores_b, rng)
        differences.append(mean_a - mean_b)
    observed = mean_of_seeds(scores_a) - mean_of_seeds(scores_b)
    low = np.percentile(differences, 2.5)
    high = np.percentile(differences, 97.5)
    return float(observed), float(low), float(high)


def frames_to_threshold(games, threshold, window=20):
    """
    First training frame at which the average score of the last `window` training games
    reaches `threshold`. Returns None if it never does.
    """
    scores = games["score"].tolist()
    frames = games["frames"].tolist()
    for i in range(window - 1, len(scores)):
        total = 0.0
        for j in range(i - window + 1, i + 1):
            total = total + scores[j]
        average = total / window
        if average >= threshold:
            return int(frames[i])
    return None


def curve_on_grid(runs, x_column, grid):
    """
    Put each run's checkpoint test scores on a common x grid (frames or CPU minutes)
    by linear interpolation, so seeds can be averaged. Returns an array (n_runs, len(grid)).
    Points beyond a run's last checkpoint are NaN.
    """
    rows = []
    for run in runs:
        checkpoints = run["checkpoints"]
        x = checkpoints[x_column].to_numpy(dtype=float)
        y = checkpoints["test_score_mean"].to_numpy(dtype=float)
        values = np.interp(grid, x, y, left=np.nan, right=np.nan)
        rows.append(values)
    return np.array(rows)
