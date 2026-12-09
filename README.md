# Learning to Play Frogger with Deep Q-Networks: Pixels vs. RAM

COGS 188 final project (Fall 2026), Mostafa Darwish.

**Report:** [FinalProject_FroggerRL.pdf](FinalProject_FroggerRL.pdf) · notebook version: [FinalProject_FroggerRL.ipynb](FinalProject_FroggerRL.ipynb)

I train DQN and Double DQN agents to play Atari Frogger (`ALE/Frogger-v5`) and compare two inputs: the game
screen (pixels) and the console's 128 bytes of memory (RAM). Every agent gets the same small budget of 1 million
frames on a 2-core CPU. Each one is then tested on 100 new games against a random agent and a script that keeps
hopping forward. Finally, the RAM agents are scaled up to the CPU time of one pixel run.

## Results

Test score is the mean over 100 new test games per seed (epsilon = 0.05), with 3 seeds per 1M-frame setup.

| Agent | Training frames | Test score | CPU minutes per run |
|---|---|---|---|
| Random agent | none | 9.2 | none |
| Tap-forward script | none | 15.8 | none |
| DQN, pixels | 1M | 17.6 | 34.7 |
| Double DQN, pixels | 1M | 16.5 | 38.6 |
| DQN, RAM | 1M | 15.8 | 5.0 |
| Double DQN, RAM | 1M | 15.0 | 5.1 |
| DQN, RAM (1 seed) | 7M | 22.1 | 40.1 |
| Double DQN, RAM (1 seed) | 7M | 24.0 | 42.8 |

- With the same 1M frames, no setup scored clearly higher than another (every 95% interval for a difference includes 0).
- RAM agents were about 7 times cheaper to train (5 vs. 35-39 CPU minutes, 359 vs. 1,765 MB of memory) but less stable.
- Double DQN cut value overestimation by about 40% for both inputs but did not raise scores.
- With the CPU time of one pixel run, RAM agents trained on 7M frames and scored 22-24, beating every pixel agent.
- No agent got a frog home in any test game.

## Repository layout

| Path | What it is |
|---|---|
| `FinalProject_FroggerRL.ipynb` / `.pdf` | the report (tables and figures are produced from `results/`) |
| `src/envs.py` | Frogger environment for both inputs (frame skip 4, sticky actions, no-op starts), frog row from RAM |
| `src/replay_buffer.py` | experience replay |
| `src/networks.py` | pixel network from lecture 21-22 (Mnih et al. 2013) and the RAM network |
| `src/dqn_agent.py` | DQN and Double DQN |
| `src/analysis.py` | loading results, bootstrap confidence intervals |
| `train.py` | trains one run; saves its state at every checkpoint so interrupted runs resume |
| `evaluate.py` | 100-game test of a trained agent (score, rows reached, frogs home, overestimation, latency) |
| `baselines.py` | random and tap-forward benchmarks on the same 100 test games |
| `run_queue.sh` | every run in the report, split across two workers |
| `results/` | per-run logs (`train_games.csv`, `checkpoints.csv`), summaries, test results and final networks |

## Reproducing the results

```bash
pip install -r requirements.txt
bash run_queue.sh A        # in one terminal
bash run_queue.sh B        # in a second terminal (each run uses one CPU thread)
python baselines.py
jupyter nbconvert --to notebook --execute FinalProject_FroggerRL.ipynb
```

On the 2-core Intel Xeon (2.1 GHz) used for the report, a 1M-frame pixel run took about 35-39 CPU minutes and a
1M-frame RAM run about 5. All 17 runs took 5.8 CPU-hours. A single run can be started directly, for example
`python train.py --algo double --obs pixels --seed 1 --frames 1000000`.
To train on a GPU add `--device cuda` (NVIDIA) or `--device mps` (Apple); the report's runs all used the CPU.

## Credits

- The frog's row is read from RAM address 44 using the mapping published by OCAtari (Delfosse et al., 2024).
- DQN design choices (replay, target network, Huber loss, life loss as episode end, test protocol) follow Mnih et al. (2015);
  Double DQN follows van Hasselt, Guez & Silver (2016). Full references are in the report.
- Atari ROMs are not included; they come with the `ale-py` package.
