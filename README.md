# Smart Dice Board Game: learning to win with Reinforcement Learning

This is a course project. An agent learns to play a board game with snakes and ladders.
In the main game, the agent **chooses** the dice value (1 to 6).
The agent learns with Reinforcement Learning (RL). Nobody tells it the best path.

- The game and the RL code are in **Go**.
- There is a terminal app (a **TUI**). You can watch the agent learn and play.
- **Python** only draws the learning curves (figures).
- The full report is in **[REPORT.md](REPORT.md)**.

![Training screen](docs/tui-train.png)

## The game

| Part | Rule |
|---|---|
| Board | squares 1 to N |
| Start / goal | square 1 / square N |
| State | the square of the agent |
| Actions | dice value 1, 2, 3, 4, 5 or 6 |
| Ladder | the agent goes up. Reward **+20** |
| Snake | the agent goes down. Reward **−20** |
| Normal square | reward **−1** |
| Move past N | not allowed: the agent **stays** on its square. Reward **−10** (this counts as one move) |
| Reach N | reward **+100** and the game ends (also when a ladder ends on N) |
| Step limit | 10 × N moves. Then the game stops (the agent did not win) |

The three main boards:

| Board | Squares | Snakes | Ladders |
|---|---|---|---|
| B30 | 30 | 3 | 3 |
| B50 | 50 | 5 | 5 |
| B100 | 100 | 8 | 8 |

Boards come from a seed, so they are the same every time.
`dicerl board B100` shows a board and its BFS shortest path.

## What is in this project

**Algorithms:** Q-Learning, SARSA, Expected SARSA, Monte Carlo control, Double Q-Learning and DQN (a small neural network, written in Go).
All of them use epsilon-greedy exploration.

**Baselines (not learning):** random policy, BFS (fewest moves) and value iteration (the true best policy for a reward table).

**All the advanced challenges:**

1. Random dice: the game rolls the dice. The agent sees the roll and can move or pass.
2. One shield: the agent can block one snake in a game.
3. Dynamic board: a new board in every game.
4. Two players: the agent plays against another player.
5. DQN vs tabular Q-Learning on bigger boards.
6. Reward design: five reward tables.

## How to run

You need **Go 1.26** (or newer). For the figures you also need **Python 3.9** (or newer).

```sh
make tui           # open the terminal app
make test          # go vet + all Go tests
make experiments   # run all experiments, about 5 minutes on 8 cores -> results/
make plots         # make the figures -> figures/ (makes .venv the first time)
make quick         # all experiments, but small and fast (for a test)
```

Without make:

```sh
go build -o bin/dicerl ./cmd/dicerl
./bin/dicerl tui -board B100
./bin/dicerl train -board B50 -algo sarsa -episodes 3000
./bin/dicerl experiment -suite core,qvs -out results
python3 -m venv .venv && .venv/bin/pip install -r plots/requirements.txt
.venv/bin/python plots/plot.py results figures
```

Experiment suites: `core`, `qvs`, `stoch`, `shield`, `dynamic`, `versus`, `dqn`, `rewards`, `sweeps` (or `all`).

## The terminal app

The menu has these screens:

| Screen | What you see |
|---|---|
| Guided demo | the 5 steps of the project demo, one after the other (press `n` for the next step) |
| Show the board | snakes, ladders, the BFS path and the best path |
| Play | the random agent, the trained agent, BFS or the best policy plays one game |
| Train an agent | live training: charts, and the best dice on every square |
| Compare algorithms | Q-Learning vs SARSA (or all algorithms) on the same board |
| Policy view | the Q values on each square |
| Settings | board, game mode, algorithm, episodes, alpha, gamma, epsilon, reward |

Keys are always shown at the bottom of the screen. `esc` goes back to the menu. In the menu, `q` quits.
In Play, the app finds an agent that can never reach the goal: it picks a move that is too far again and again, it goes round a loop, or it passes on every roll.
Then the game stops, says why, and auto play turns off. Press `a` to go on.
You can start in another game mode: `./bin/dicerl tui -mode versus` (modes: `choose`, `random+pass`, `random`, `random+shield`, `dynamic`, `versus`).

| | |
|---|---|
| ![Board](docs/tui-board.png) | ![Play](docs/tui-play.png) |
| ![Compare](docs/tui-compare.png) | ![Train](docs/tui-train.png) |

## Folders

```
cmd/dicerl/          the program (tui, board, train, experiment)
internal/board/      boards, board maker, BFS
internal/env/        the game: choose dice, random dice, shield, dynamic board, two players
internal/rl/         tabular algorithms and epsilon-greedy
internal/rl/dqn/     DQN: neural network, Adam, replay buffer
internal/plan/       value iteration, exact game length and win chance
internal/train/      training loop, greedy tests, convergence
internal/experiment/ all experiments for the report
internal/tui/        the terminal app
plots/plot.py        figures (Python + matplotlib)
results/             experiment results (CSV, JSON, summary.md)
figures/             figures for the report
```
