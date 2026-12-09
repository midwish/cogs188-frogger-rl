"""
The two benchmark agents, tested with exactly the same protocol as the trained agents
(same 100 test seeds, sticky actions, no-op starts, 5-minute cap).

    random       - picks one of the 5 actions uniformly at random
    tap forward  - alternates UP and NOOP (holding UP only produces one hop)

Usage:
    python baselines.py
"""
import csv
import json
import os
import random
import time

import numpy as np

from evaluate import EVAL_FIRST_SEED, play_test_game
from src.envs import N_ACTIONS, make_env


def random_policy(decision):
    return random.randrange(N_ACTIONS)


def tap_forward_policy(decision):
    if decision % 2 == 0:
        return 1  # UP
    return 0  # NOOP


def main(n_games=100, out_dir="results/baselines"):
    os.makedirs(out_dir, exist_ok=True)
    random.seed(0)
    env = make_env("ram")  # the observation is never used, so either input type gives the same games
    policies = [("random", random_policy), ("tap_forward", tap_forward_policy)]
    for policy in policies:
        name = policy[0]
        function = policy[1]
        start = time.time()
        games = []
        for game in range(n_games):
            games.append(play_test_game(None, env, EVAL_FIRST_SEED + game, 0.0, 0.99, policy=function))
        with open(os.path.join(out_dir, f"{name}_eval_games.csv"), "w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["game", "seed", "score", "decisions", "homes", "furthest_row_mean", "lives_finished"])
            for i in range(len(games)):
                g = games[i]
                writer.writerow([i, g["seed"], g["score"], g["decisions"], g["homes"],
                                 round(g["furthest_row_mean"], 3), g["lives_finished"]])
        scores = []
        for g in games:
            scores.append(g["score"])
        summary = {
            "agent": name,
            "games": n_games,
            "score_mean": float(np.mean(scores)),
            "score_std": float(np.std(scores)),
            "homes_total": int(sum(g["homes"] for g in games)),
            "furthest_row_mean": float(np.mean([g["furthest_row_mean"] for g in games])),
            "decisions_mean": float(np.mean([g["decisions"] for g in games])),
            "eval_wall_seconds": round(time.time() - start, 1),
        }
        with open(os.path.join(out_dir, f"{name}_summary.json"), "w") as f:
            json.dump(summary, f, indent=2)
        print(f"{name}: score {summary['score_mean']:.1f} +/- {summary['score_std']:.1f}, "
              f"homes {summary['homes_total']}, furthest row {summary['furthest_row_mean']:.2f}, "
              f"{summary['decisions_mean']:.0f} decisions per game", flush=True)


if __name__ == "__main__":
    main()
