# Report: Smart Dice Board Game with Reinforcement Learning

This report uses simple English. All numbers come from the files in `results/`.
You can make them again with `make experiments` and `make plots`.

## Contents

1. [Short summary](#1-short-summary)
2. [The game and the MDP](#2-the-game-and-the-mdp)
3. [Algorithms](#3-algorithms)
4. [How we measure](#4-how-we-measure)
5. [Main experiments: three boards](#5-main-experiments-three-boards)
6. [Q-Learning vs SARSA](#6-q-learning-vs-sarsa)
7. [Env A: learned policy vs BFS](#7-env-a-learned-policy-vs-bfs)
8. [Challenge 1 and Env B: random dice](#8-challenge-1-and-env-b-random-dice)
9. [Challenge 2: one shield](#9-challenge-2-one-shield)
10. [Challenge 3 and Env C: dynamic board](#10-challenge-3-and-env-c-dynamic-board)
11. [Challenge 4: two players](#11-challenge-4-two-players)
12. [Challenge 5: DQN](#12-challenge-5-dqn)
13. [Challenge 6: reward design](#13-challenge-6-reward-design)
14. [Board layout, episodes and board size](#14-board-layout-episodes-and-board-size)
15. [Answers to the questions](#15-answers-to-the-questions)
16. [Research question: why RL if we have BFS?](#16-research-question-why-rl-if-we-have-bfs)
17. [Limits](#17-limits)

## 1. Short summary

- **All learning agents reach the goal in 100% of games** on the three boards (30, 50 and 100 squares).
  A random agent needs 13.9, 18.2 and 31.1 moves. The trained agents need 3, 5 and 10 moves.
- **Q-Learning learns fastest.** It converges at episode 6, 10 and 35 (B30, B50, B100).
  SARSA needs 7, 40 and 127 episodes. Monte Carlo is the slowest (42, 152 and 1282).
- **Q-Learning, SARSA and Expected SARSA find the best policy in 10 of 10 seeds on every board.**
  We check this with value iteration, which knows the full game.
- **The learned policy is not always the BFS path.** On B100, BFS needs 9 moves (reward 115).
  The agents learn a 10-move path with reward 133, because it takes ladders (+20) and no snake.
  The BFS path even lands on a snake on purpose (60 → 38), because the ladder 43 → 90 is near its end.
- **Random dice:** the learned policies are close to the best policy. On B100 the expected reward is
  113.8 (Q-Learning) vs 114.6 (best) vs 34.0 (no decisions).
- **Reward design matters a lot.** With +60 for a ladder, the agents walk in loops (ladder up, snake down) and never finish.
  Even the reward table from the project text has such a loop on 32% of random 100-square boards and on 85% of 200-square boards.
- **Changing board:** an agent that only knows its square fails (45% wins). An agent that sees the next 6 squares wins 98%.
  But a very simple hand rule ("go as far as you can now") is better than both learned agents.
- **Two players:** the learned agents win about 100% of games against all three opponents. They learn to land on the other player and send it back to square 1.

## 2. The game and the MDP

### Rules

- The board has squares 1 to N. The agent starts on square 1. The goal is square N.
- In the main game the agent **chooses** the dice value: 1, 2, 3, 4, 5 or 6.
- Target square = square + dice value.
- **Move past N:** this is not allowed. The agent **stays** on its square and gets **−10**.
  This counts as one move. (We keep the action, but we punish it. The agent must learn not to do it.)
- If the target square is the start of a ladder or a snake, the agent jumps at once.
- Rewards (the "spec" reward table from the project text):

| What happens | Reward |
|---|---|
| Reach square N | +100 (the game ends) |
| Land on a ladder | +20 |
| Land on a snake | −20 |
| Land on a normal square | −1 |
| Move past N (stay) | −10 |

- If a ladder ends on N, the reward is +100 (not +20). Reaching the goal always gives +100.
- **Step limit:** a game stops after 10 × N moves. This is a "cut", not a real end.
  When a game is cut, the agent still uses Q(s', a') of the last square in its update.
  So the agent does not learn "the game ends here".

**How we make boards.** A board comes from a seed, so it is the same every time.
There is no snake or ladder on square 1 or on square N.
A square has at most one snake or ladder.
A snake or ladder never ends on the start of another one.
The goal can always be reached.

### The game as an MDP

A Markov Decision Process (MDP) has states, actions, rewards, transitions and a discount.

| Part | Main game (agent chooses the dice) |
|---|---|
| States S | the square: {1, 2, …, N}. Square N is the end state. |
| Actions A | {1, 2, 3, 4, 5, 6} |
| Transition | fixed: one action always gives the same next square |
| Reward | the table above |
| Discount γ | 0.99 |

The game is **Markov**: the next square and the reward depend only on the square now and the action now.
The squares before do not change anything.

**Random dice (Challenge 1, Env B).** Now the game rolls the dice, not the agent.
The roll is part of the *environment*. It is not an action. So we must change the MDP:

| Part | Random dice game |
|---|---|
| States | (square, roll) — the agent sees the roll before it decides |
| Actions | Move (go roll squares) or Pass (stay, reward −1) |
| Transition | random: the next roll is 1 to 6, each with chance 1/6 |

If there is no Pass action, the agent has **no decision** at all.
Then the game is a *Markov reward process*, not an MDP. RL can only learn the value V(s) of each square (prediction).
It cannot learn a policy, because there is nothing to choose.
We test this case too (section 8).

**Shield (Challenge 2).** State = (square, roll, shield left: 0 or 1).
Actions = Move, Pass, or Move with shield. The shield blocks a snake on this move.
The shield is used up only when it really blocks a snake.

**Two players (Challenge 4).** State = (my square, other player's square).
Players take turns. If you land on the square of the other player, they go back to square 1.
A win gives +100. A loss gives −100.

**Dynamic board (Challenge 3, Env C).** A new board for every game.
State = what the agent can see (see section 10).

## 3. Algorithms

We use five tabular algorithms and one deep algorithm.
All of them choose actions with **epsilon-greedy**. With chance ε the agent takes a random action.
Else it takes the action with the highest Q value. If two actions have the same value, it picks one of them at random.

| Algorithm | Type | Update target for Q(s, a) |
|---|---|---|
| Q-Learning | off-policy TD | r + γ · max over a' of Q(s', a') |
| SARSA | on-policy TD | r + γ · Q(s', a'), where a' is the action the agent really takes next |
| Expected SARSA | on-policy TD | r + γ · (average of Q(s', ·) under the epsilon-greedy policy) |
| Monte Carlo control | on-policy, full game | the real total reward from (s, a) to the end of the game (every visit) |
| Double Q-Learning | off-policy TD | two Q tables; one chooses the action, the other gives its value |
| DQN | off-policy, neural network | like Q-Learning, but Q comes from a small neural network |

**Settings (the same for all tabular runs):** α = 0.1, γ = 0.99, Q starts at 0.
ε starts at 1 and goes down (exponential) to 0.01 at 60% of the training. Then it stays at 0.01.

**DQN settings:** two hidden layers with 64 units (ReLU), Adam (learning rate 0.001), batch 64, replay buffer 50 000,
target network copy every 500 steps, one training step every 4 moves (after 500 warm-up moves), Double-DQN target, Huber loss, rewards × 0.01.
Input ("look" features, 37 numbers): square / N, and for each dice value: the target square / N, the jump size / N,
and four flags (move past N, snake, ladder, goal).

**Baselines (they do not learn):**

- **Random policy:** a random dice value every move.
- **BFS:** breadth-first search on the board graph. It finds the fewest moves to the goal.
- **Value iteration:** it uses the full model of the game. It finds the true best policy for a reward table and a discount.
  We use it as "the best possible" line in the plots. RL agents never see it.

## 4. How we measure

- **Seeds:** every result is the mean of 10 runs with different seeds (some big tests use fewer; the tables say so).
- **Training curves:** reward, moves and success for every training episode (with exploring).
- **Greedy test:** every few episodes we stop and play with ε = 0 (no exploring).
  On a fixed board with chosen dice, one game is enough, because nothing is random.
  With random dice we play 300 games.
- **Final test:** the greedy test at the end of training.
- **Success:** the agent reaches the goal before the step limit.
- **Convergence episode (our rule):** the first greedy test after which *every later test* stays close to the final test.
  Close means: the same success rate (or within 2 standard errors) and a total reward within 1% (or within 2 standard errors).
  In the main game the final test must also win 100%. If not, we say "not converged".
- **Best game:** the greedy game has the same total reward as value iteration. We count how many seeds reach it.

## 5. Main experiments: three boards

The boards (green = ladder, red = snake). Grey line: BFS path. Blue line: path of the trained Q-Learning agent.

![Boards](figures/boards.png)

| Board | Ladders | Snakes |
|---|---|---|
| B30 | 6→16, 19→27, 20→24 | 12→1, 23→10, 28→13 |
| B50 | 15→22, 20→26, 27→49, 28→46, 38→47 | 10→3, 24→6, 36→13, 41→30, 43→25 |
| B100 | 20→48, 35→75, 36→70, 42→51, 43→90, 46→73, 47→71, 63→87 | 25→7, 60→38, 64→28, 66→52, 74→61, 76→30, 82→55, 95→79 |

`./bin/dicerl board B100` prints a board, its BFS path and its best path.

We train every algorithm with 10 seeds: 1 500 episodes on B30, 2 500 on B50 and 4 000 on B100.

### Results

"Moves", "Reward" and "Success" are from the final greedy test (mean ± standard deviation over 10 seeds).
"Train reward" is the mean reward per episode during all of training (with exploring).
"Best game" = how many seeds play a game with the best possible reward (from value iteration).
"Ep. to best" = the first episode after which the greedy game is always the best game (mean over the seeds that reach it).

**B30** (BFS: 3 moves, reward 140. Best reward: 140 in 3 moves.)

| Algorithm | Success | Moves | Reward | Train reward | Converged (episode) | Best game | Ep. to best |
|---|---|---|---|---|---|---|---|
| Q-Learning | 100% | 3.0 | 140.0 | 135.6 | 6 ± 2 | 10/10 | 13 |
| SARSA | 100% | 3.0 | 140.0 | 135.5 | 7 ± 3 | 10/10 | 14 |
| Expected SARSA | 100% | 3.0 | 140.0 | 135.6 | 7 ± 3 | 10/10 | 13 |
| Monte Carlo | 100% | 3.4 ± 0.7 | 139.6 ± 0.7 | 133.7 | 42 ± 42 | 7/10 | 66 |
| Double Q | 100% | 3.1 ± 0.3 | 139.9 ± 0.3 | 135.4 | 7 ± 3 | 9/10 | 10 |
| Random policy | 100% | 13.9 | 64.7 | 61.4 | – | – | – |

**B50** (BFS: 5 moves, reward 138. Best reward: 138 in 5 moves.)

| Algorithm | Success | Moves | Reward | Train reward | Converged (episode) | Best game | Ep. to best |
|---|---|---|---|---|---|---|---|
| Q-Learning | 100% | 5.0 | 138.0 | 133.3 | 10 ± 5 | 10/10 | 19 |
| SARSA | 100% | 5.0 | 138.0 | 133.5 | 40 ± 29 | 10/10 | 99 |
| Expected SARSA | 100% | 5.0 | 138.0 | 133.7 | 28 ± 19 | 10/10 | 87 |
| Monte Carlo | 100% | 5.3 ± 0.5 | 137.7 ± 0.5 | 131.8 | 152 ± 93 | 7/10 | 311 |
| Double Q | 100% | 5.0 | 138.0 | 133.5 | 20 ± 12 | 10/10 | 42 |
| Random policy | 100% | 18.2 | 53.5 | 53.2 | – | – | – |

**B100** (BFS: 9 moves, reward 115. Best reward: 133 in 10 moves.)

| Algorithm | Success | Moves | Reward | Train reward | Converged (episode) | Best game | Ep. to best |
|---|---|---|---|---|---|---|---|
| Q-Learning | 100% | 10.0 | 133.0 | 126.7 | 35 ± 18 | 10/10 | 56 |
| SARSA | 100% | 10.0 | 133.0 | 127.2 | 127 ± 32 | 10/10 | 160 |
| Expected SARSA | 100% | 10.0 | 133.0 | 127.2 | 110 ± 26 | 10/10 | 155 |
| Monte Carlo | 100% | 10.1 ± 0.3 | 132.9 ± 0.3 | 124.9 | 1282 ± 394 | 9/10 | 2226 |
| Double Q | 100% | 10.0 | 133.0 | 126.7 | 67 ± 29 | 10/10 | 112 |
| Random policy | 100% | 31.1 | 34.8 | 34.0 | – | – | – |

**Success during training** was also 100% for all agents: with 10 × N moves, even a random agent reaches the goal.

### Learning curves

Total reward per episode (during training, with exploring):

![Reward](figures/core_reward.png)

Moves per episode (log scale):

![Moves](figures/core_moves.png)

Success rate. In this game every agent reaches the goal, so here we show a harder success:
the part of seeds where the greedy game is the best possible game.

![Success](figures/core_success.png)

Convergence episode (log scale):

![Convergence](figures/convergence.png)

**What we see.**
All TD methods (Q-Learning, SARSA, Expected SARSA, Double Q) learn quickly, because each step gives an update.
Monte Carlo must wait for the end of a game. Its updates are also noisy: one bad move late in the game changes the total reward of all moves before it.
So Monte Carlo needs many more episodes, and on B30 and B50 3 of 10 seeds stay one move away from the best game.
Double Q is a little slower than Q-Learning, because each Q table gets only half of the updates.

## 6. Q-Learning vs SARSA

**With epsilon going down to 0.01** (section 5), both learn the same final policy. Q-Learning is faster (B100: 35 vs 127 episodes).
SARSA learns the value of what it really does. While epsilon is still big, this includes random moves, so its Q values change more slowly.

**With a constant epsilon** (0.10 or 0.25, the agent explores all the time), the two algorithms behave differently.
We look at the second half of training (10 seeds):

| Board | ε | Online reward: Q-Learning | Online reward: SARSA | Snakes per game: Q-Learning | Snakes per game: SARSA |
|---|---|---|---|---|---|
| B30 | 0.10 | 137.2 | **137.4** | 0.063 | **0.055** |
| B50 | 0.10 | 135.4 | **136.0** | 0.062 | **0.050** |
| B100 | 0.10 | 129.6 | **129.7** | 0.098 | **0.095** |
| B30 | 0.25 | 133.9 | **134.2** | 0.112 | **0.086** |
| B50 | 0.25 | 132.0 | **132.8** | 0.153 | **0.122** |
| B100 | 0.25 | 122.8 | **124.8** | 0.327 | **0.244** |

**SARSA gets more reward while it explores, in all 6 cases, and it lands on fewer snakes.**
This is like the "cliff walking" example: SARSA knows that it will sometimes make a random move,
so it likes squares where a random move does not hit a snake. Q-Learning learns the best path *as if* it never explores.
Its path can go close to snakes, and its random moves then hit them more often.

On B100 with ε = 0.25, the greedy path of SARSA also has less snake risk: 0.048 vs 0.056 for Q-Learning.
(Snake risk = the chance that a random dice value from a square on the path hits a snake.)
SARSA's greedy policy also changes more: with ε = 0.25 its greedy test is stable only after episode 1772 ± 1714 (Q-Learning: 26 ± 11).
With ε = 0.10 some SARSA seeds end with a longer path (10.2 ± 0.4 moves; Q-Learning 10.0).

![Q vs SARSA online](figures/q_vs_sarsa.png)

Greedy test (no exploring) with epsilon going down:

![Q vs SARSA greedy](figures/q_vs_sarsa_greedy.png)

You can also see this live in the TUI: menu → *Compare algorithms* (press `e` to change epsilon).

## 7. Env A: learned policy vs BFS

| Board | BFS: moves / reward | Best reward (value iteration): moves / reward | Q-Learning: moves / reward | Seeds on the BFS path |
|---|---|---|---|---|
| B30 | 3 / 140 | 3 / 140 | 3 / 140 | 10/10 |
| B50 | 5 / 138 | 5 / 138 | 5 / 138 | 10/10 |
| B100 | 9 / 115 | 10 / 133 | 10 / 133 | 0/10 |

The B100 paths:

- BFS (9 moves): 1 → 7 → 13 → 19 → 20▲48 → 54 → 60▼38 → 43▲90 → 96 → 100.
  It lands on the snake at 60 **on purpose**: the snake goes down to 38, and from 38 the ladder 43 → 90 is one move away.
  For "fewest moves" this is the best. But the snake costs −20.
- Q-Learning (10 moves): 1 → 7 → 13 → 18 → 20▲48 → 53 → 58 → 63▲87 → 90 → 96 → 100.
  Two ladders, no snake: reward 133. Value iteration says that 133 is the best possible reward.

So **the agent does not learn the shortest path. It learns the path with the most reward.**
With the "step" reward table (−1 for every move, see section 13), the learned path **is** the BFS path in 10 of 10 seeds on every board.
The reward table says what "best" means.

## 8. Challenge 1 and Env B: random dice

Now the game rolls the dice. The agent sees the roll and chooses **Move** or **Pass** (stay, −1).
We train 5 seeds: 6 000 episodes (B30), 10 000 (B50) and 20 000 (B100).
Because the game is random now, we can compute the *exact* expected values of a policy from the model (a Markov chain).
We use them to test the learned policies without noise.

| Board | Policy | Expected moves | Expected reward | Passes per game |
|---|---|---|---|---|
| B30 | No decisions (always move) | 14.1 | 62.3 | 0 |
| B30 | Best policy (value iteration) | 15.0 | 128.0 | – |
| B30 | Q-Learning | 15.0 | 128.0 | 11.5 |
| B30 | SARSA | 15.0 | 128.0 | 11.3 |
| B30 | Monte Carlo | 13.8 | 118.0 | 7.8 |
| B50 | No decisions | 18.3 | 53.2 | 0 |
| B50 | Best policy | 16.6 | 126.4 | – |
| B50 | Q-Learning | 17.1 | 125.0 | 10.2 |
| B50 | SARSA | 16.6 | 123.5 | 10.0 |
| B50 | Monte Carlo | 17.6 | 109.1 | 8.5 |
| B100 | No decisions | 31.2 | 34.0 | 0 |
| B100 | Best policy | 28.4 | 114.6 | – |
| B100 | Q-Learning | 29.0 | 113.8 | 14.6 |
| B100 | SARSA | 29.4 | 113.2 | 16.0 |
| B100 | Expected SARSA | 29.1 | 113.0 | 15.6 |
| B100 | Double Q | 28.7 | 113.6 | 14.1 |
| B100 | Monte Carlo | 28.7 | 98.8 | 11.1 |

(Moves include passes. The chance to win within the step limit of 10 × N moves is 1.000 for all policies.)

![Expected reward](figures/stoch_return.png)

**Chance to win and game length.** The plot shows the exact chance that the game has ended after t moves:

![Chance to win](figures/stoch_win.png)

On B100 the learned policy wins within 30 moves with chance 0.64 (best policy 0.65, no decisions 0.56).
On B30 the best policy is *slower* than "always move" (15.0 vs 14.1 moves), but it gets much more reward (128 vs 62).
**Why?** Pass costs only −1, but a ladder gives +20 and a snake −20. So the best policy often waits for a good roll:
it passes when the roll would hit a snake, and it waits for a roll that hits a ladder.
This is a good example of question 7: the policy follows the reward, not the game length.

The TD methods are close to the best policy. Monte Carlo is clearly worse here: with random dice its returns are very noisy.

**No decisions at all.** If Pass is not allowed, the agent cannot choose anything.
Then RL can only *predict* the value of each square. We compare TD(0) and Monte Carlo prediction (α = 0.05, 3 000 episodes) with the exact values:

| Board | Exact V(square 1) | Monte Carlo | TD(0) | Error (RMSE): Monte Carlo | Error (RMSE): TD(0) |
|---|---|---|---|---|---|
| B30 | 55.5 | 56.0 | 38.4 | 8.4 | 12.5 |
| B50 | 44.5 | 44.9 | 17.6 | 10.1 | 24.2 |
| B100 | 23.8 | 21.6 | −3.2 | 9.2 | 22.1 |

![TD vs MC prediction](figures/stoch_td.png)

Here Monte Carlo learns faster. The big reward (+100) is at the end of the game.
Monte Carlo gives it to all squares of the game at once. TD(0) moves it back only one square per visit, so it needs many more games.
TD(0) has less noise, so in the long run its error keeps going down, while Monte Carlo stops at about 9.

## 9. Challenge 2: one shield

The agent has one shield in each game. The game rolls the dice (no Pass here).
When the roll would hit a snake, the agent can choose "Move with shield": the snake does nothing, and the shield is gone.
The state has one more part: shield left (0 or 1).
(With chosen dice, a shield is not useful: the agent can always choose a dice value that does not hit a snake.)

| Board | Policy | Expected moves | Expected reward | Shield used (per game) | Length of blocked snake |
|---|---|---|---|---|---|
| B30 | No shield | 14.1 | 62.3 | – | – |
| B30 | Rule: use it on the first snake | 12.0 | 69.8 | 0.56 | 13.3 |
| B30 | Best policy (value iteration) | 12.0 | 69.8 | 0.56 | 13.3 |
| B30 | Q-Learning | 12.0 | 69.8 | 0.56 | 13.3 |
| B50 | No shield | 18.3 | 53.2 | – | – |
| B50 | Rule: first snake | 16.1 | 67.0 | 0.57 | 12.7 |
| B50 | Best policy | 16.1 | 67.0 | 0.57 | 12.7 |
| B50 | Q-Learning | 16.1 | 67.0 | 0.57 | 12.7 |
| B100 | No shield | 31.2 | 34.0 | – | – |
| B100 | Rule: first snake | 27.8 | 48.0 | 0.73 | 23.8 |
| B100 | Best policy (goal: best reward) | 27.1 | 53.2 | 0.58 | 18.1 |
| B100 | Best policy (goal: fewest moves) | 27.0 | 50.4 | 0.60 | 25.2 |
| B100 | Q-Learning | 27.3 | 51.1 | 0.66 | 21.6 |
| B100 | SARSA | 27.3 | 51.2 | 0.66 | 21.6 |

On B30 and B50 the simple rule is already the best, and all agents find it.
On B100 the agents learn to **keep the shield** for some snakes, and they get more reward than the rule (51.1 vs 48.0, best 53.2).

![Shield](figures/shield.png)

**Which snake gets the shield?** We thought: the longest snake. But this is not true.

- No good policy blocks the snake 64 → 28 (length 36). From 28 the ladders at 35 and 36 are close, so this snake costs less than its length.
- The snake 76 → 30 (length 46) is blocked by the "fewest moves" policy, but **never** by the "best reward" policy.
  After a fall to 30, the ladders 35 → 75 and 36 → 70 are only 5 and 6 squares away, and each ladder gives +20. So for reward this snake is cheap.

So the real cost of a snake depends on what is near its end. And again, the reward table changes the behaviour.

## 10. Challenge 3 and Env C: dynamic board

Now the board changes in **every game**. Each board has 100 squares, 8 snakes and 8 ladders.
Training uses a pool of 2 000 boards (Q-Learning: 20 000 games, DQN: 3 000 games, 3 seeds).
The test uses 100 other boards (never seen in training), one greedy game on each.
We only use boards where the spec rewards have no paying loop (see section 13), so "best" always means "reach the goal".

What can the agent see?

- **Square only:** like before. But the same square has different snakes on different boards, so this is not enough.
- **Next 6 squares:** for each dice value, the type of the target square: past the goal, snake, normal, ladder or goal.
  This gives 5⁶ = 15 625 states. The agent does not know where it is.
- **DQN:** the square, and for each dice value the target square and the jump size (37 numbers).

| Agent | Wins on 100 new boards | Moves / BFS moves (games that win) |
|---|---|---|
| BFS (knows each board) | 100% | 1.00 (6.2 moves) |
| Rule: go as far as you can now | 100% | 1.12 |
| Q-Learning, sees square only | 45% | 2.76 |
| Q-Learning, sees square only, new board every 200 games | 40% | 2.43 |
| Q-Learning, sees next 6 squares | 98% | 1.98 |
| DQN, sees next 6 squares + square | 98% | 1.46 |
| Random policy | 100% | 5.93 |

![Dynamic board](figures/dynamic.png)

**What we see.**

- The agent that only knows its square **cannot generalize**. It learns "the average board", and on a new board it often gets stuck (45% wins).
- The agents that **see the squares in front** generalize well (98% wins on boards they never saw).
  They learn simple ideas: take a ladder, do not take a snake, do not move past the goal.
- DQN plays shorter games (1.46× BFS), because it also sees how long a ladder is.
- **But the simple rule "go as far as you can now" is better (1.12×).** On these boards the one-step choice is almost always good.
  An RL agent needs the right inputs and many games to learn what this rule says in one line.

**Adaptation.** We train Q-Learning on B100 (3 000 games), then change to a new board.
We compare "keep the old Q table" (warm start) with "start with a new Q table" (scratch). Both get 3 000 games and the same epsilon (0.5 → 0.01).

| | Wins at the first test | Final moves | Final reward |
|---|---|---|---|
| Warm start | 30% | 10.3 ± 2.3 | 145.5 ± 11.3 |
| From scratch | 100% | 8.5 ± 0.5 | 145.0 ± 11.6 |
| Best policy on the new board (value iteration) | – | 8 | 156 |

![Adaptation](figures/adapt.png)

The old Q table **hurts** at the start. It sends the agent to old ladders that are not there now, and the agent often gets stuck (30% wins at the first test).
At the end the two are about the same (reward 145.5 vs 145.0), and both are below the best (156).
So the old table does not help. For a tabular agent that sees only its square, the old knowledge belongs to the old board.

## 11. Challenge 4: two players

Two players take turns on the same board. Both choose their dice value. Who starts is random.
If a player lands on the square of the other player, the other player goes back to square 1.
The agent sees (my square, other square). It gets +100 for a win, −100 for a loss, and the normal rewards for its moves.

Opponents (they do not learn):

- **random:** a random dice value.
- **greedy:** goes as far as it can now. It sends the agent back if it can.
- **racer:** follows the BFS shortest path. It does not care about the agent.

Win rate in the final test (5 seeds; 30 000 games on B50, 60 000 on B100):

| Board | Opponent | Random agent | BFS racer agent | Q-Learning | SARSA |
|---|---|---|---|---|---|
| B50 | random | 50% | 99% | 99% | 99% |
| B50 | greedy | 1% | 0% | 100% | 100% |
| B50 | racer | 2% | 39% | 100% | 100% |
| B100 | random | 50% | 100% | 100% | 100% |
| B100 | greedy | 0% | 0% | 100% | 100% |
| B100 | racer | 1% | 43% | 100% | 99% |

![Two players](figures/versus.png)

**What we see.**

- Planning alone is not enough. The BFS racer agent loses against the racer opponent (39–43%), because it never thinks about the other player.
  Against the greedy opponent it never finishes (0%): the greedy player sends it back again and again.
- The learned agents win almost every game. They send the opponent back to square 1 about **once per game** (1.0 captures per game vs greedy and racer),
  and they keep away from squares where the opponent can catch them.
- Q-Learning learns faster than SARSA (B100 vs racer: converged at episode 6 720 vs 24 240).

Here RL is useful: the best move depends on the other player, and BFS on the board alone does not see that.

## 12. Challenge 5: DQN

We compare tabular Q-Learning with DQN on three loop-free boards: B100, G200 (200 squares, 16 snakes, 16 ladders) and G400 (400 squares, 34 + 34).
DQN has two kinds of input: "look" features (37 numbers, see section 3) and one-hot (one input for each square, so it is close to a table).
3 seeds each; 1 500, 2 000 and 3 000 episodes.

| Board | Algorithm | Final reward | Moves | Seeds with the best game | Episodes to the best game | Time per run |
|---|---|---|---|---|---|---|
| B100 (best: 133 in 10 moves; BFS: 9 moves) | Q-Learning | 133.0 | 10.0 | 3/3 | 50 | < 0.1 s |
| | DQN, look | 132.3 ± 1.2 | 10.7 ± 1.2 | 2/3 | 1 400 | 27 s |
| | DQN, one-hot | 133.0 | 10.0 | 3/3 | 450 | 23 s |
| G200 (best: 173 in 12 moves; BFS: 7 moves, 136) | Q-Learning | 148.3 ± 21.4 | 8.7 ± 2.9 | 1/3 | 132 | < 0.1 s |
| | DQN, look | 167.7 ± 2.3 | 17.3 ± 2.3 | 0/3 | never | 51 s |
| | DQN, one-hot | 171.7 ± 1.5 | 13.3 ± 1.5 | 1/3 | 1 914 | 45 s |
| G400 (best: 176 in 9 moves; BFS: 8 moves) | Q-Learning | 176.0 | 9.0 | 3/3 | 733 | < 0.1 s |
| | DQN, look | 174.3 ± 2.1 | 10.7 ± 2.1 | 1/3 | 3 000 | 60 s |
| | DQN, one-hot | 176.0 | 9.0 | 3/3 | 2 800 | 50 s |

(Runs used 8 CPU cores at the same time, so the times are only good for comparing.)

![DQN](figures/dqn.png)

**What we see.**

- **Tabular Q-Learning is better on these boards.** It needs fewer episodes (B100: 50 vs 450 to 1 400) and about 1 000 times less computer time.
  Even for N = 400 the Q table has only 2 406 numbers, so a table is no problem.
- **DQN is less stable.** In the plot, the greedy test of DQN sometimes jumps to hundreds of moves.
  The network changes, and for some time the greedy policy walks in a circle until the step limit.
- **On G200 all methods have problems.** In 2 of 3 seeds Q-Learning stops at the short path (reward 136, 7 moves).
  It never finds the best path with more ladders (173, 12 moves), because epsilon is already small.
  DQN one-hot gets a higher mean reward here (171.7). But it also reaches the exact best game in only 1 of 3 seeds.
- **One-hot DQN is better than "look" DQN on a fixed board.** On one board each square is different, and one-hot can learn each square alone.
  The "look" features are useful when the board changes (section 10): there DQN wins 98% on new boards, and a table over squares cannot work at all.

**So:** DQN is not needed when the table is small. It is useful when the state is too big for a table, or when we want to generalize to new boards.

## 13. Challenge 6: reward design

We train Q-Learning (10 seeds) with 5 reward tables:

| Name | Goal | Ladder | Snake | Normal | Past N | Note |
|---|---|---|---|---|---|---|
| spec | +100 | +20 | −20 | −1 | −10 | the table from the project text |
| sparse | +100 | 0 | 0 | 0 | 0 | only the goal counts |
| step | −1 | −1 | −1 | −1 | −1 | every move costs 1, so V = −(moves to the goal) |
| ladder-hack | +100 | **+60** | −20 | −1 | −10 | a big ladder reward |
| potential | spec + γΦ(s') − Φ(s) | | | | | shaping with Φ(s) = 50 · s / N, Φ(goal) = 0 |

Boards: LOOP50 (a hand-made board with ladder 10 → 20 and snake 22 → 8 close together), B50, B100, and TRAP200 (a random 200-square board where the spec table has a paying loop).

| Board | Reward | Success | Moves | Episodes to the best game | Ladders per training game |
|---|---|---|---|---|---|
| LOOP50 | spec | 100% | 6.1 | 188 | 1.9 |
| LOOP50 | sparse | 100% | 6.4 | 5 (but 6 of 10 seeds on the shortest path) | 1.9 |
| LOOP50 | step | 100% | 6.0 | 1060 | 1.6 |
| LOOP50 | ladder-hack | **0%** | 500 (step limit) | never | **74.7** |
| LOOP50 | potential | 100% | 6.3 | 150 | 1.9 |
| B50 | spec | 100% | 5.0 | 19 | 2.0 |
| B50 | sparse | 100% | 5.0 | 5 | 2.0 |
| B50 | step | 100% | 5.0 | 968 | 1.9 |
| B50 | ladder-hack | **0%** | 500 | never | **52.6** |
| B50 | potential | 100% | 5.0 | 17 | 2.0 |
| B100 | spec | 100% | 10.0 | 56 | 2.0 |
| B100 | sparse | 100% | 9.5 | 5 (but 5 of 10 seeds on the shortest path) | 1.9 |
| B100 | step | 100% | 9.0 | 2636 | 1.8 |
| B100 | ladder-hack | **20%** | 802 | never | **232** |
| B100 | potential | 100% | 10.0 | 28 | 2.0 |
| TRAP200 | spec | **0%** | 2000 (step limit) | never | **709** |
| TRAP200 | sparse | 100% | 7.0 | 5 | 2.3 |
| TRAP200 | step | 100% | 7.0 | 1627 | 2.3 |
| TRAP200 | ladder-hack | **0%** | 2000 | never | **779** |
| TRAP200 | potential | **0%** | 2000 | never | **613** |

"Episodes to the best game" = the agent plays the best game for *its own* reward table (checked with value iteration).

![Rewards](figures/rewards.png)

**What we see.**

- **ladder-hack → reward hacking.** A ladder up and a snake down make a loop. With +60 for the ladder and −20 for the snake, one loop pays about +40.
  So the best policy is to walk in the loop forever. Value iteration agrees: on all 4 boards the best policy never reaches the goal.
  The agent learns this well: 53 to 779 ladders per game, and it stops only at the step limit.
- **The spec table can be hacked too.** On TRAP200 one long snake jumps back over two ladders: +20 +20 −20 is more than the steps in between.
  So even the table from the project text makes the agent loop on this board.
  We counted how often this happens on random boards (N/12 snakes and ladders):

  ![Loops](figures/loops.png)

  On big boards almost every random board has such a loop. **The −1 per move is too small against +20 for a ladder.**
  This is why we use loop-free boards for the big tests (DQN, board size, dynamic board).
- **sparse** looks fast (episode 5), but only because every path gets +100. It does not care about the number of moves,
  so half of the seeds on B100 take a longer path.
- **step** always learns the true shortest path (10 of 10 seeds), and it can never be hacked (every move costs).
  But it is slow (968 to 2 636 episodes): all Q values start at 0, so every new action looks good and the agent explores a lot.
- **potential** shaping helps a little: it reaches the best game faster than spec on all three normal boards (150 vs 188, 17 vs 19, 28 vs 56 episodes).
  Theory says that potential shaping keeps the same best policy. Our results agree: on TRAP200 it loops just like spec.
  **Shaping cannot fix a bad reward table.**

## 14. Board layout, episodes and board size

For these tests we make **5 loop-free boards for each setting** and train Q-Learning on each (3 seeds each, so 15 runs).
"Moves to converge" = all the moves of training until the convergence episode. This is the real work of learning.

### Number and place of snakes and ladders (N = 100)

| Setting | BFS moves | Random agent: moves | Q-Learning: moves to converge | Random boards with a paying loop |
|---|---|---|---|---|
| no snakes, no ladders | 17.0 | 33 | 23 337 | 0% |
| 4 snakes, 4 ladders | 8.6 | 37 | 5 600 | 3% |
| 8 snakes, 8 ladders | 7.6 | 43 | 5 064 | 34% |
| 12 snakes, 12 ladders | 5.0 | 43 | 4 910 | 62% |
| 16 snakes, 16 ladders | 5.4 | 64 | 7 089 | 89% |
| 8 snakes, no ladders | 17.0 | 97 | 26 549 | 0% |
| 16 snakes, no ladders | 18.0 | 602 | 64 977 | 0% |
| no snakes, 8 ladders | 6.4 | 22 | 698 | 0% |
| no snakes, 16 ladders | 5.0 | 19 | 4 128 | 0% |
| 8 snakes near the start | 6.6 | 31 | 2 659 | 4% |
| 8 snakes in the middle | 6.6 | 33 | 4 498 | 33% |
| 8 snakes near the goal | 7.2 | 54 | 4 142 | 32% |

![Board layout](figures/board_layout.png)

### Episode budget (B100)

We train with only 10 to 3 200 episodes (10 seeds). Epsilon goes down over the given number of episodes.

| Episodes | Q-Learning: seeds with the best game | SARSA | Expected SARSA |
|---|---|---|---|
| 10 | 0/10 | 0/10 | 0/10 |
| 20 | 6/10 | 3/10 | 5/10 |
| 50 | 9/10 | 8/10 | 8/10 |
| 100 | 9/10 | 9/10 | 10/10 |
| 400 | 10/10 | 10/10 | 10/10 |
| 3 200 | 10/10 | 10/10 | 10/10 |

![Budget](figures/budget.png)

### Board size (N/12 snakes and N/12 ladders)

| N | Q table size | BFS moves | Random agent: moves | Converged (episode) | Moves to converge | Random boards with a paying loop |
|---|---|---|---|---|---|---|
| 30 | 186 | 4.2 | 13 | 12 ± 6 | 134 | 0% |
| 50 | 306 | 4.8 | 21 | 29 ± 28 | 455 | 4% |
| 100 | 606 | 7.6 | 43 | 140 ± 283 | 2 833 | 34% |
| 200 | 1 206 | 5.4 | 76 | 182 ± 336 | 3 661 | 85% |
| 400 | 2 406 | 7.0 | 127 | 856 ± 885 | 23 036 | 100% |

![Size](figures/size.png)

## 15. Answers to the questions

**Q5. Why can this game be modeled as a Markov Decision Process?**
The next square and the reward depend only on the square now and the action now. The squares before do not matter (the Markov property).
There are a finite number of states (squares) and actions (dice values), a clear reward for each move, and an end state (square N).
So the game has all parts of an MDP. With random dice it is still an MDP, but the state must also hold the roll, and the dice becomes part of the transition (section 2).

**Q6. What is the difference between the state space and the action space?**
The state space is *where the agent is*: S = {1, …, N} (N squares). The action space is *what the agent can do*: A = {1, …, 6}.
The agent does not choose its state. It chooses an action, and the game gives the next state.
The Q table has one row per state and one column per action: (N + 1) × 6 numbers.
In the extensions the state grows (roll, shield, other player's square), but the action space stays small.

**Q7. How does the reward function affect the learned policy?**
A lot. The agent learns the policy with the most reward, not "the shortest path".
- On B100 the spec table gives a 10-move path with two ladders. The step table gives the 9-move BFS path (section 7).
- +60 for a ladder makes the agent walk in loops forever (reward hacking, section 13). Even the spec table does this on some big boards.
- The sparse table does not care about the number of moves.
- With random dice, Pass (−1) is cheap, so the best policy waits for good rolls and the game gets longer (section 8).
- With a shield, the reward table changes which snake gets blocked (section 9).

**Q8. What is the role of epsilon-greedy exploration?**
The agent must try actions to learn their value. With ε the agent takes a random action, so it finds ladders and finds out where snakes are.
Without exploring, it would repeat the first path it found.
We start with ε = 1 (all random) and go down to 0.01, so the agent explores first and then uses what it learned.
If ε stays high, the agent keeps making random moves. With ε = 0.25 the online reward on B100 is only about 123–125, but the greedy policy gets 133 (section 6).
Exploring also changes *what* SARSA learns (Q9, Q10).

**Q9. What is the difference between Q-Learning and SARSA?**
Both are TD methods and update Q(s, a) after each move.
Q-Learning uses the best next action: target = r + γ · max Q(s', a'). It is **off-policy**: it learns the greedy policy while it explores.
SARSA uses the next action that it really takes: target = r + γ · Q(s', a'). It is **on-policy**: it learns the value of the epsilon-greedy policy, with its random moves.

**Q10. Why might Q-Learning converge to a different policy from SARSA?**
SARSA's values include the cost of its own random moves. Next to a snake, a random move can hit the snake, so SARSA gives these squares a lower value
and prefers a safer path. Q-Learning assumes it will play the best move next, so it does not see this risk.
Our results with constant ε show this. SARSA gets more reward while it explores (6 of 6 cases), and it lands on fewer snakes (section 6).
On B100 its greedy path also has less snake risk. When ε goes down to almost 0, the two policies become the same (section 5).

**Q11. How do the number and location of snakes and ladders affect learning?**
- **Ladders** make the game shorter and learning cheaper (8 ladders, no snakes: 698 moves to converge; no jumps: 23 337).
- **Snakes** make exploring hard. A random agent needs 602 moves per game with 16 snakes and no ladders, and learning needs 64 977 moves.
- **Many snakes and ladders together** make loops that pay with the spec rewards (89% of boards with 16 + 16). Then the agent may loop forever.
- **Snakes near the goal** make random games longer (54 vs 31 moves), because a fall near the end loses a lot of progress.
  Snakes near the start cost less (2 659 moves to converge vs 4 100 to 4 500).
- Also the **end** of a snake matters: a snake that ends near a ladder costs little (section 9).

**Q12. Can the agent learn a good policy with fewer training episodes?**
Yes. On B100, 50 episodes are enough for the best game in 9 of 10 seeds (Q-Learning), and 400 episodes for all seeds and all three algorithms.
With 10 episodes, no seed finds it. Q-Learning converges at episode 35 on B100.
So the 4 000 episodes of the main test are much more than needed. The board is small (606 Q values), and every move gives an update.
But too few episodes can also make a trap. On a square that the agent has not seen much, the best value can be a move that is too far, or "pass" for every roll.
Then the agent stays on the same square, sees the same state, and makes the same pick again, for ever.
We saw this in the app with Monte Carlo and DQN after 100 episodes when the board is new every game, and with the table agents after 100 to 300 episodes with random dice and pass.
The app now finds this and stops the game. In our tests, it did not happen after 3 000 episodes (the default in the app).

**Q13. What happens when the board size increases?**
- The Q table grows with N (186 values for N = 30, 2 406 for N = 400).
- Early games are much longer (a random agent needs 13 moves on 30 squares and 127 on 400), so each early episode costs more.
- The work to learn grows fast: 134 moves to converge on N = 30, 23 036 on N = 400. The convergence episode goes from 12 to 856.
- On big boards, paying loops become very common with the spec rewards (100% of random boards with 400 squares).
  So the reward table must change on big boards, for example a bigger cost per move.
- Tabular Q-Learning still works well up to N = 400. DQN does not help here (section 12).

**Q14. How does the learned policy compare with the optimal policy obtained using BFS?**
BFS gives the fewest moves. RL gives the most reward. They are the same on B30 and B50 (3 and 5 moves).
On B100 they are different: BFS uses 9 moves (reward 115) and the agents use 10 moves (reward 133).
Value iteration shows that the agents found the true best policy for the spec reward (10 of 10 seeds).
With the step reward (−1 per move) the objective is "fewest moves", and then the learned policy is the BFS path in 10 of 10 seeds.
So, for a fair comparison you must first say what "best" means. For our main tables: best = most expected reward (γ = 0.99).

## 16. Research question: why RL if we have BFS?

**When BFS (or another planning method) is better:**
- The board is fixed, we know it fully, and the dice is chosen. Then BFS finds the shortest path in less than a millisecond.
  RL needs many games (35 to 1 282 episodes on B100) and gives no guarantee.
- If we know the full model, even with random dice, value iteration gives the exact best policy, also in milliseconds.
  In this project we used value iteration as the "true answer" to check the RL agents.
- With a good simple rule, like on the dynamic board, a hand rule can beat RL (1.12× vs 1.46× BFS moves).

**When RL gives more:**
- **Random dice (Env B).** BFS has no answer for chance. It cannot say "pass now and wait for a better roll". RL learns this from games, close to the best (113.8 vs 114.6).
- **Unknown model.** RL does not need to know where the snakes are, or the dice rules. It only needs to play. Planning needs the full model first.
- **Other players.** The best move depends on the other player. BFS ignores the other player and wins only 39–43% against the racer. RL wins about 100%.
- **Other goals than "fewest moves".** RL optimizes any reward (ladders, risk, a shield). For BFS you must change the problem by hand.
- **Changing boards (Env C).** An RL agent with the right inputs learns one policy for all boards (98% wins on new boards). But it needs good inputs: with "square only" it fails.

**Limits of RL that we saw:** it needs many games; Monte Carlo is slow; the results change from seed to seed;
it can learn to hack the reward (loops); and old knowledge can hurt on a new board.

**Our answer:** for the main game (fixed board, chosen dice, fewest moves) BFS is simpler and better.
RL is worth it when the game is random, when there is another player, when we do not know the model, or when the goal is not simply "fewest moves".

## 17. Limits

- Some tests use few seeds (3 or 5), because they are slow (DQN, random dice, two players).
- We did not tune α, γ or the DQN settings much. Other settings may change the speed numbers.
- Our convergence rule uses 1% of the final reward. On B100 1% is 1.3, so a game with one more normal move (−1) still counts as "converged".
  This is why we also report "best game" and "episodes to the best game".
- The dynamic board, board size and DQN tests use only loop-free boards, so the reward always points to the goal.
- The opponents in the two-player game do not learn. Two learning agents together would be a harder test.

## How to make all results again

```sh
make test          # unit tests
make experiments   # results/*.csv, results/summary.json, results/summary.md (about 5 minutes on 8 cores)
make plots         # figures/*.png
```

All boards and agents use fixed seeds, so the numbers are the same each time.
