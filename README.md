# Snake AI: Search vs Reinforcement Learning

**One Snake environment, five controllers: A\*, Dijkstra, greedy best-first search, a safe random baseline and deep Q-learning, compared under identical rules.**

![A* controller playing Snake](docs/astar-demo.gif)

*The A\* controller, recorded from `python game.py --mode astar`.*

## The question

> How do informed search, uninformed search and reinforcement learning compare on score, survival, path efficiency and compute cost in the same dynamic environment?

Snake is a useful test bed because the obstacle (your own body) changes with every move, so a path that was safe a moment ago can trap you later.

## Controllers

| Mode | Approach | What it shows |
| --- | --- | --- |
| `astar` | A\* with a Manhattan-distance heuristic | Informed search: fewer nodes explored for the same path |
| `dijkstra` | Uniform-cost search | The cost of searching without a heuristic |
| `greedy_best_first` | Always step towards the nearest food | Fast, but short-sighted |
| `safe_random` | Random legal move that avoids immediate death | Baseline |
| `reinforced_learning` | Deep Q-network over relative turns (straight, left, right) | Learns from reward alone; trains a population of agents across generations |
| `player` | Arrow keys | Human baseline |

The Q-network sees a compact relative state: danger ahead, left and right, the current direction, food direction and tail position. A pre-trained checkpoint (`snake_rl_model.pth`) is included, so RL mode doesn't start from zero.

## Quick start

```bash
git clone https://github.com/devalfie/snake-ai-pathfinding-study.git
cd snake-ai-pathfinding-study
python -m pip install -r requirements.txt

python game.py --mode astar
python game.py --mode reinforced_learning   # watch a population of 20 agents train
python game.py --mode player                # play yourself
```

`python game.py --help` lists every mode. Population size, seed and speed settings are constants at the top of `game.py`.

## Measuring

`metrics.py` records every episode (score, length, food collected, survival, duration) and per-move data, and exports them as JSON to `MetricStorage/` for analysis. `MetricStorage/demo_metrics.json` shows the format.

For a fair comparison:

1. Fix the board size, speed and random seed.
2. Change **one** variable at a time.
3. Run each controller for the same number of episodes.
4. Compare mean score, survival rate, steps per food and decision time per move.

## Project structure

| File | Purpose |
| --- | --- |
| `game.py` | Game loop, rendering, mode selection, RL population mode |
| `astar.py`, `dijkstra.py`, `greedy_best_first.py`, `safe_random.py` | Search-based controllers |
| `reinforced_learning.py` | DQN agent, replay memory, training and population management |
| `metrics.py` | Episode and move recording, JSON export |
| `tests/` | pytest suite covering pathfinding, metrics and each controller |

## Tests

```bash
python -m pip install pytest
python -m pytest
```

## Limitations

Results come from one grid-based simulation and may not generalise to other environments. Search performance depends on board size, and RL results vary with initialisation, training time, reward design and hyperparameters. Treat all of these as experimental variables and record them.
