"""
Final test of trained agents: 100 new games each (seeds the agents never trained on),
epsilon = 0.05, at most 5 minutes of play per game (the protocol of Mnih et al. 2015).

For every game it records the score, number of decisions, frogs that reached a home bay,
and the furthest row the frog reached in each life (0 = start, 6 = middle sidewalk, 12 = home).

For the whole run it also records:
    decision latency  - milliseconds for one forward pass of the network
    overestimation    - the network's predicted value max_a Q(s, a) compared with the
                        discounted (clipped) reward that actually followed until the life ended

Usage:
    python evaluate.py --run results/dqn_pixels_seed1
    python evaluate.py --all
"""
import argparse
import csv
import glob
import json
import os
import random
import time

import numpy as np
import torch

from src.dqn_agent import DQNAgent
from src.envs import N_ACTIONS, frog_row, make_env

EVAL_FIRST_SEED = 100000
EVAL_MAX_DECISIONS = 4500  # 5 minutes of play


def play_test_game(agent, env, seed, epsilon, gamma, policy=None):
    """
    Play one full game without learning.
    agent: a DQNAgent, or None when `policy` (a function of the decision number) chooses actions.
    Returns a dict of game statistics plus per-decision predicted values and actual returns.
    """
    obs, info = env.reset(seed=seed)
    lives = info["lives"]
    score = 0.0
    decisions = 0
    homes = 0
    row = frog_row(env)
    furthest_this_life = row
    furthest_rows = []
    pending_home = False
    waiting_for_respawn = False  # after a death the frog sits on its death row until it respawns

    predicted = []     # max_a Q(s, a) at each decision
    clipped = []       # clipped reward of each decision
    segment_end = []   # True when a life was lost or the game ended at that decision
    latencies = []

    done = False
    while not done:
        if agent is not None:
            start = time.perf_counter()
            q = agent.q_values(obs)
            latencies.append(time.perf_counter() - start)
            predicted.append(float(np.max(q)))
            if random.random() < epsilon:
                action = random.randrange(N_ACTIONS)
            else:
                action = int(np.argmax(q))
        else:
            action = policy(decisions)

        obs, reward, terminated, truncated, info = env.step(action)
        decisions = decisions + 1
        score = score + reward
        life_lost = info["lives"] < lives
        lives = info["lives"]
        previous_row = row
        row = frog_row(env)

        # A frog that reaches row 12 only counts as home if it gets back to the start without
        # losing a life (jumping into an occupied bay kills the frog, and the game takes the
        # life away on the same decision).
        if life_lost:
            pending_home = False
        elif pending_home and row != 12:
            homes = homes + 1  # the frog left the home row alive, so a new frog was sent out
            pending_home = False
        if row == 12 and previous_row != 12 and not life_lost:
            pending_home = True

        # A new frog can respawn and hop within one decision (4 frames), so the respawn is
        # detected either by the frog being back on row 0 or by it scoring a new point.
        if waiting_for_respawn:
            if row == 0 or reward > 0:
                waiting_for_respawn = False
                furthest_this_life = row
        elif row > furthest_this_life:
            furthest_this_life = row
        if life_lost or terminated:
            furthest_rows.append(furthest_this_life)
            furthest_this_life = 0
            waiting_for_respawn = True

        clipped.append(float(np.sign(reward)))
        segment_end.append(life_lost or terminated)
        if terminated or truncated or decisions >= EVAL_MAX_DECISIONS:
            done = True

    # Discounted return that actually followed each decision, until the life ended
    actual = [0.0] * len(clipped)
    running = 0.0
    for t in range(len(clipped) - 1, -1, -1):
        if segment_end[t]:
            running = clipped[t]
        else:
            running = clipped[t] + gamma * running
        actual[t] = running
    # Decisions after the last life ended have an unfinished return, so leave them out
    last_end = -1
    for t in range(len(segment_end)):
        if segment_end[t]:
            last_end = t
    valid = last_end + 1

    # Average furthest row over the lives that finished (or the current life if none finished)
    if len(furthest_rows) > 0:
        furthest_row_mean = float(np.mean(furthest_rows))
    else:
        furthest_row_mean = float(furthest_this_life)

    # Predicted values only exist when a network chose the actions
    if agent is not None:
        predicted_kept = predicted[:valid]
    else:
        predicted_kept = []

    result = {
        "seed": seed,
        "score": score,
        "decisions": decisions,
        "homes": homes,
        "furthest_row_mean": furthest_row_mean,
        "lives_finished": len(furthest_rows),
        "predicted": predicted_kept,
        "actual": actual[:valid],
        "latencies": latencies,
    }
    return result


def evaluate_run(run_dir, n_games=100, epsilon=0.05, device="cpu"):
    with open(os.path.join(run_dir, "summary.json")) as f:
        summary = json.load(f)
    settings = summary["settings"]
    torch.set_num_threads(1)
    random.seed(0)

    agent = DQNAgent(settings["obs"], N_ACTIONS, double=(settings["algo"] == "double"), gamma=settings["gamma"],
                     device=device)
    agent.load(os.path.join(run_dir, "model.pt"))
    env = make_env(settings["obs"])

    start = time.time()
    games = []
    all_predicted = []
    all_actual = []
    all_latencies = []
    for game in range(n_games):
        result = play_test_game(agent, env, EVAL_FIRST_SEED + game, epsilon, settings["gamma"])
        games.append(result)
        all_predicted.extend(result["predicted"])
        all_actual.extend(result["actual"])
        all_latencies.extend(result["latencies"])

    with open(os.path.join(run_dir, "eval_games.csv"), "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["game", "seed", "score", "decisions", "homes", "furthest_row_mean", "lives_finished"])
        for i in range(len(games)):
            g = games[i]
            writer.writerow([i, g["seed"], g["score"], g["decisions"], g["homes"], round(g["furthest_row_mean"], 3),
                             g["lives_finished"]])

    scores = []
    homes_total = 0
    furthest_rows = []
    for g in games:
        scores.append(g["score"])
        homes_total = homes_total + g["homes"]
        furthest_rows.append(g["furthest_row_mean"])
    eval_summary = {
        "run": summary["run"],
        "algo": settings["algo"],
        "obs": settings["obs"],
        "seed": settings["seed"],
        "frames": summary["frames"],
        "games": n_games,
        "epsilon": epsilon,
        "score_mean": float(np.mean(scores)),
        "score_std": float(np.std(scores)),
        "homes_total": int(homes_total),
        "furthest_row_mean": float(np.mean(furthest_rows)),
        "predicted_value_mean": float(np.mean(all_predicted)),
        "actual_return_mean": float(np.mean(all_actual)),
        "overestimation": float(np.mean(all_predicted) - np.mean(all_actual)),
        "latency_ms": float(np.mean(all_latencies) * 1000),
        "eval_wall_seconds": round(time.time() - start, 1),
    }
    with open(os.path.join(run_dir, "eval_summary.json"), "w") as f:
        json.dump(eval_summary, f, indent=2)
    print(summary["run"], "| score", round(eval_summary["score_mean"], 1), "+/-", round(eval_summary["score_std"], 1),
          "| homes", eval_summary["homes_total"], "| furthest row", round(eval_summary["furthest_row_mean"], 2),
          "| overestimation", round(eval_summary["overestimation"], 3))
    return eval_summary


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run", default=None)
    parser.add_argument("--all", action="store_true")
    parser.add_argument("--results", default="results")
    parser.add_argument("--games", type=int, default=100)
    parser.add_argument("--skip-done", action="store_true", help="skip runs that already have eval_summary.json")
    parser.add_argument("--device", default="cpu", help='"cpu", "cuda" or "mps"')
    args = parser.parse_args()

    run_dirs = []
    if args.run is not None:
        run_dirs.append(args.run)
    if args.all:
        for path in sorted(glob.glob(os.path.join(args.results, "*", "model.pt"))):
            run_dirs.append(os.path.dirname(path))
    for run_dir in run_dirs:
        if args.skip_done and os.path.exists(os.path.join(run_dir, "eval_summary.json")):
            continue
        evaluate_run(run_dir, n_games=args.games, device=args.device)


if __name__ == "__main__":
    main()
