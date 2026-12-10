"""
Train one DQN or Double DQN agent on Atari Frogger.

Examples:
    python train.py --algo dqn --obs pixels --seed 1
    python train.py --algo double --obs ram --seed 2 --frames 1000000

Writes results/<algo>_<obs>_seed<seed>/ with:
    train_games.csv   one row per training game (score, length, epsilon, time)
    checkpoints.csv   every checkpoint: score of the current policy on 5 test games, loss, mean Q, speed
    summary.json      settings, model size, total wall-clock and CPU time, peak memory
    model.pt          final network weights
"""
import argparse
import csv
import json
import os
import random
import resource
import time

import numpy as np
import torch

from src.dqn_agent import DQNAgent
from src.envs import N_ACTIONS, make_env, obs_shape
from src.networks import count_parameters
from src.replay_buffer import ReplayBuffer

FRAMES_PER_DECISION = 4
EVAL_MAX_DECISIONS = 4500  # 5 minutes of play (18,000 frames), the cap used by Mnih et al. 2015
GAME_COLUMNS = ["decision", "frames", "score", "length", "epsilon", "wall_s", "cpu_s"]
CHECKPOINT_COLUMNS = ["decision", "frames", "test_score_mean", "test_score_std", "loss_mean", "q_mean",
                      "epsilon", "wall_s", "cpu_s", "decisions_per_s"]


def get_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--algo", choices=["dqn", "double"], default="dqn")
    parser.add_argument("--obs", choices=["pixels", "ram"], default="pixels")
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--frames", type=int, default=1000000, help="training budget in emulator frames")
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--gamma", type=float, default=0.99)
    parser.add_argument("--buffer", type=int, default=50000)
    parser.add_argument("--batch", type=int, default=32)
    parser.add_argument("--learning-starts", type=int, default=10000, help="decisions before learning starts")
    parser.add_argument("--train-every", type=int, default=4)
    parser.add_argument("--target-every", type=int, default=1000)
    parser.add_argument("--eps-start", type=float, default=1.0)
    parser.add_argument("--eps-end", type=float, default=0.01)
    parser.add_argument("--eps-fraction", type=float, default=0.1, help="fraction of training spent lowering epsilon")
    parser.add_argument("--checkpoint-every", type=int, default=25000, help="decisions between checkpoints")
    parser.add_argument("--checkpoint-games", type=int, default=5)
    parser.add_argument("--eval-epsilon", type=float, default=0.05)
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument("--device", default="cpu", help='"cpu", "cuda" (NVIDIA GPU) or "mps" (Apple GPU)')
    parser.add_argument("--out", default="results")
    parser.add_argument("--tag", default="", help="extra text added to the run name")
    return parser.parse_args()


def linear_epsilon(step, total_decay_steps, eps_start, eps_end):
    """Epsilon falls in a straight line from eps_start to eps_end, then stays at eps_end."""
    if step >= total_decay_steps:
        return eps_end
    fraction = step / total_decay_steps
    return eps_start + fraction * (eps_end - eps_start)


def play_games(agent, env, n_games, epsilon, first_seed):
    """Play full games without learning and return the score of each one."""
    scores = []
    for game in range(n_games):
        obs, info = env.reset(seed=first_seed + game)
        score = 0.0
        steps = 0
        done = False
        while not done:
            action = agent.act(obs, epsilon)
            obs, reward, terminated, truncated, info = env.step(action)
            score = score + reward
            steps = steps + 1
            if terminated or truncated or steps >= EVAL_MAX_DECISIONS:
                done = True
        scores.append(score)
    return scores


def average(values):
    """Mean of a list, or nan if the list is empty."""
    if len(values) == 0:
        return float("nan")
    return float(np.mean(values))


def main():
    args = get_args()
    torch.set_num_threads(args.threads)
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    run_name = args.algo + "_" + args.obs + "_seed" + str(args.seed) + args.tag
    run_dir = os.path.join(args.out, run_name)
    os.makedirs(run_dir, exist_ok=True)
    if os.path.exists(os.path.join(run_dir, "summary.json")):
        print(run_name, "already finished, skipping")
        return

    total_steps = args.frames // FRAMES_PER_DECISION
    decay_steps = int(total_steps * args.eps_fraction)

    env = make_env(args.obs)
    test_env = make_env(args.obs)
    env.action_space.seed(args.seed)
    agent = DQNAgent(args.obs, N_ACTIONS, double=(args.algo == "double"), lr=args.lr, gamma=args.gamma,
                     device=args.device)
    buffer = ReplayBuffer(args.buffer, obs_shape(args.obs))

    # log files: one row per training game and one row per checkpoint
    games_file = open(os.path.join(run_dir, "train_games.csv"), "w", newline="")
    games_writer = csv.writer(games_file)
    games_writer.writerow(GAME_COLUMNS)
    checkpoints_file = open(os.path.join(run_dir, "checkpoints.csv"), "w", newline="")
    checkpoints_writer = csv.writer(checkpoints_file)
    checkpoints_writer.writerow(CHECKPOINT_COLUMNS)

    obs, info = env.reset(seed=args.seed)

    start_wall = time.time()
    start_cpu = time.process_time()
    last_checkpoint_wall = start_wall
    last_checkpoint_step = 0

    lives = info["lives"]
    games_played = 0
    game_score = 0.0
    game_length = 0
    losses = []
    q_means = []

    for step in range(1, total_steps + 1):
        epsilon = linear_epsilon(step, decay_steps, args.eps_start, args.eps_end)
        action = agent.act(obs, epsilon)
        next_obs, reward, terminated, truncated, info = env.step(action)

        # Losing a life counts as the end of an episode for learning (Mnih et al. 2015),
        # so the agent learns that dying cuts off future reward. The game itself keeps going.
        life_lost = info["lives"] < lives
        lives = info["lives"]
        done_for_learning = terminated or truncated or life_lost
        clipped_reward = float(np.sign(reward))  # reward clipping to -1, 0, +1
        buffer.add(obs, action, clipped_reward, float(done_for_learning))

        game_score = game_score + reward
        game_length = game_length + 1
        obs = next_obs

        if terminated or truncated:
            games_played = games_played + 1
            wall_now = time.time() - start_wall
            cpu_now = time.process_time() - start_cpu
            games_writer.writerow([step, step * FRAMES_PER_DECISION, game_score, game_length, round(epsilon, 4),
                                   round(wall_now, 2), round(cpu_now, 2)])
            obs, info = env.reset()
            lives = info["lives"]
            game_score = 0.0
            game_length = 0

        if step > args.learning_starts and step % args.train_every == 0:
            loss, q_mean = agent.learn(buffer.sample(args.batch))
            losses.append(loss)
            q_means.append(q_mean)

        if step % args.target_every == 0:
            agent.update_target()

        if step % args.checkpoint_every == 0:
            now = time.time()
            speed = (step - last_checkpoint_step) / (now - last_checkpoint_wall)
            test_scores = play_games(agent, test_env, args.checkpoint_games, args.eval_epsilon, first_seed=50000)
            loss_mean = average(losses)
            q_mean_all = average(q_means)
            wall_now = time.time() - start_wall
            cpu_now = time.process_time() - start_cpu
            checkpoints_writer.writerow([step, step * FRAMES_PER_DECISION, float(np.mean(test_scores)),
                                         float(np.std(test_scores)), loss_mean, q_mean_all, round(epsilon, 4),
                                         round(wall_now, 2), round(cpu_now, 2), round(speed, 1)])
            checkpoints_file.flush()
            games_file.flush()
            print(run_name, "decision", step, "of", total_steps, "| test score", round(float(np.mean(test_scores)), 1),
                  "| loss", round(loss_mean, 4), "| Q", round(q_mean_all, 2), "| epsilon", round(epsilon, 3))
            losses = []
            q_means = []
            last_checkpoint_wall = time.time()
            last_checkpoint_step = step

    agent.save(os.path.join(run_dir, "model.pt"))
    games_file.close()
    checkpoints_file.close()

    summary = {
        "run": run_name,
        "settings": vars(args),
        "decisions": total_steps,
        "frames": total_steps * FRAMES_PER_DECISION,
        "games_played": games_played,
        "parameters": count_parameters(agent.q_net),
        "wall_seconds": round(time.time() - start_wall, 1),
        "cpu_seconds": round(time.process_time() - start_cpu, 1),
        "peak_memory_mb": round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024, 1),
        "torch_threads": args.threads,
        "torch_version": torch.__version__,
    }
    with open(os.path.join(run_dir, "summary.json"), "w") as f:
        json.dump(summary, f, indent=2)
    print(run_name, "done in", round(summary["wall_seconds"] / 60, 1), "minutes")


if __name__ == "__main__":
    main()
