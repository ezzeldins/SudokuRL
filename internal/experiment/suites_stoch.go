package experiment

import (
	"math"

	"github.com/ezzeldins/SudokuRL/internal/board"
	"github.com/ezzeldins/SudokuRL/internal/env"
	"github.com/ezzeldins/SudokuRL/internal/plan"
	"github.com/ezzeldins/SudokuRL/internal/rl"
	"github.com/ezzeldins/SudokuRL/internal/train"
)

var stochEpisodes = map[string]int{"B30": 6000, "B50": 10000, "B100": 20000}

// exactRow makes a summary row for a fixed policy with exact math (no training).
func exactRow(suite string, b *board.Board, name, variant string, m env.Model, pol []int) (Row, plan.ChainResult) {
	ch := plan.EvalPolicy(m, pol, 10*b.N)
	row := Row{Suite: suite, Board: b.Name, Algo: name, Variant: variant, Conv: -1,
		Success: ch.WinProb, Moves: ch.ExpLen, Reward: ch.ExpReturn, Extra: map[string]float64{}}
	row.Extra["exact_len"] = ch.ExpLen
	row.Extra["exact_win"] = ch.WinProb
	row.Extra["exact_return"] = ch.ExpReturn
	return row, ch
}

// ---------- Challenge 1 / Env B: random dice ----------

func suiteStoch(c ctx) {
	seeds := c.n(5, 2)
	no := false
	var specs []RunSpec
	for _, b := range presets() {
		for _, a := range rl.TabularNames {
			for s := 1; s <= seeds; s++ {
				n := c.n(stochEpisodes[b.Name], stochEpisodes[b.Name]/5)
				specs = append(specs, RunSpec{Board: b, Algo: a, Episodes: n, Seed: uint64(s), Mode: "random", Pass: true,
					EvalEvery: max(1, n/50), EvalRuns: 300, Full: &no})
			}
		}
	}
	rs := runMany(specs)
	keys, groups := group(rs, func(r run) string { return r.Spec.Board.Name + "|" + r.Spec.Algo })
	done := map[string]bool{}
	winT := c.out.Table("stoch_win_by_t", "board", "policy", "t", "win_prob")
	for _, k := range keys {
		g := groups[k]
		b := g[0].Spec.Board
		model := env.NewSingle(b, g[0].Spec.EnvConfig(), 1)
		if !done[b.Name] {
			done[b.Name] = true
			// Pure chance: always move (action 0). This has no decisions.
			pure := make([]int, model.NumStates())
			row, ch := exactRow("stoch", b, "Pure chance (always move)", "exact", model, pure)
			c.out.AddRow(row)
			addWinByT(winT, b.Name, "Pure chance", ch)
			vi := plan.ValueIteration(model, 0.99)
			row, ch = exactRow("stoch", b, "Value Iteration (best policy)", "exact", model, vi.Policy)
			c.out.AddRow(row)
			addWinByT(winT, b.Name, "Value Iteration", ch)
		}
		algo := rl.PrettyName(g[0].Spec.Algo)
		res := results(g)
		c.out.AddCurve("stoch", b.Name, algo, "", "train", Curve(res, 300))
		c.out.AddCurve("stoch", b.Name, algo, "", "eval", EvalCurve(res))
		row := Summarize("stoch", b.Name, algo, "", res)
		// Exact numbers for the learned greedy policy.
		var ln, win, ret, passes []float64
		for i, r := range g {
			pol := GreedyPolicy(r.L, model.NumStates())
			ch := plan.EvalPolicy(model, pol, 10*b.N)
			ln, win, ret = append(ln, ch.ExpLen), append(win, ch.WinProb), append(ret, ch.ExpReturn)
			if i == 0 {
				addWinByT(winT, b.Name, algo, ch)
			}
			p := 0.0
			for _, st := range r.Res.Episodes[len(r.Res.Episodes)/2:] {
				p += float64(st.Events[env.Pass])
			}
			passes = append(passes, p/float64(len(r.Res.Episodes)-len(r.Res.Episodes)/2))
		}
		row.Extra["exact_len"], _ = meanSD(ln)
		row.Extra["exact_win"], _ = meanSD(win)
		row.Extra["exact_return"], _ = meanSD(ret)
		row.Extra["passes_per_ep"], _ = meanSD(passes)
		c.out.AddRow(row)
	}
	tdPrediction(c)
}

func addWinByT(t *Table, boardName, policy string, ch plan.ChainResult) {
	for i, w := range ch.WinByT {
		if i%2 == 0 && i <= 200 {
			t.Add(boardName, policy, i, w)
		}
	}
}

// tdPrediction: with no decisions, RL can only predict values.
// We compare TD(0) and Monte Carlo with the exact values.
func tdPrediction(c ctx) {
	seeds := c.n(5, 2)
	t := c.out.Table("stoch_td", "board", "algo", "episode", "rmse", "rmse_sd", "v_start", "v_start_exact")
	for _, b := range presets() {
		cfg := env.Config{Mode: env.Random, Rewards: env.SpecRewards()}
		model := env.NewSingle(b, cfg, 1)
		exact := plan.ValueIteration(model, 0.99).V // one action, so this is policy evaluation
		// States that the agent can stand on.
		var states []int
		for s := 0; s < model.NumStates(); s++ {
			pos, _, _ := model.Decode(s)
			if pos >= 1 && pos < b.N && b.Dest(pos) == pos {
				states = append(states, s)
			}
		}
		vStartExact := 0.0
		for _, o := range model.Start() {
			vStartExact += o.P * exact[o.S]
		}
		every := 25
		n := c.n(3000, 1000)
		for _, a := range []string{"qlearning", "mc"} {
			curves := make([][][2]float64, seeds) // per seed: (rmse, vstart) per checkpoint
			var specs []RunSpec
			for s := 1; s <= seeds; s++ {
				idx := s - 1
				specs = append(specs, RunSpec{Board: b, Algo: a, Episodes: n, Seed: uint64(s), Mode: "random",
					EvalEvery: n, EvalRuns: 10,
					Params: rl.Params{Alpha: 0.05, Gamma: 0.99, Epsilon: 0},
					Eps:    rl.Constant(0),
					OnEp: func(ep int, l rl.Learner, _ train.EpisodeStat) {
						if (ep+1)%every != 0 {
							return
						}
						q := l.(rl.Tabular).QTable()
						se := 0.0
						for _, s := range states {
							d := q[s][0] - exact[s]
							se += d * d
						}
						vs := 0.0
						for _, o := range model.Start() {
							vs += o.P * q[o.S][0]
						}
						curves[idx] = append(curves[idx], [2]float64{math.Sqrt(se / float64(len(states))), vs})
					}})
			}
			runMany(specs)
			name := "TD(0)"
			if a == "mc" {
				name = "Monte Carlo"
			}
			for i := range curves[0] {
				var rm, vs []float64
				for _, cv := range curves {
					if i < len(cv) {
						rm, vs = append(rm, cv[i][0]), append(vs, cv[i][1])
					}
				}
				m, sd := meanSD(rm)
				v, _ := meanSD(vs)
				t.Add(b.Name, name, (i+1)*every, m, sd, v, vStartExact)
			}
		}
	}
}

// ---------- Challenge 2: shield ----------

// shieldStats plays many games with a policy and measures how the shield is used.
func shieldStats(b *board.Board, cfg env.Config, pol []int, games int) (used, blockedLen, moves float64) {
	e := env.NewSingle(b, cfg, 777)
	var lens []float64
	for g := 0; g < games; g++ {
		st, steps := train.Play(e, func(o rl.Obs) int { return pol[o.S] }, 10*b.N, false, nil)
		moves += float64(st.Moves)
		for _, s := range steps {
			if s.Info.Event == env.Blocked {
				lens = append(lens, float64(s.Info.Target-b.Dest(s.Info.Target)))
			}
		}
	}
	m, _ := meanSD(lens)
	return float64(len(lens)) / float64(games), m, moves / float64(games)
}

func meanSnakeLen(b *board.Board) float64 {
	var l []float64
	for _, s := range b.Snakes() {
		l = append(l, float64(s.Len()))
	}
	m, _ := meanSD(l)
	return m
}

func suiteShield(c ctx) {
	seeds := c.n(5, 2)
	no := false
	algos := []string{"qlearning", "sarsa", "expsarsa", "doubleq", "mc"}
	var specs []RunSpec
	for _, b := range presets() {
		for _, a := range algos {
			for s := 1; s <= seeds; s++ {
				n := c.n(stochEpisodes[b.Name], stochEpisodes[b.Name]/5)
				specs = append(specs, RunSpec{Board: b, Algo: a, Episodes: n, Seed: uint64(s), Mode: "random", Shield: true,
					EvalEvery: max(1, n/50), EvalRuns: 300, Full: &no})
			}
		}
	}
	rs := runMany(specs)
	keys, groups := group(rs, func(r run) string { return r.Spec.Board.Name + "|" + r.Spec.Algo })
	done := map[string]bool{}
	games := c.n(3000, 500)
	use := c.out.Table("shield_use", "board", "policy", "snake_from", "snake_len", "times_blocked_per_game")
	for _, k := range keys {
		g := groups[k]
		b := g[0].Spec.Board
		cfg := g[0].Spec.EnvConfig()
		model := env.NewSingle(b, cfg, 1)
		ns := model.NumStates()
		if !done[b.Name] {
			done[b.Name] = true
			// No shield at all.
			noCfg := cfg
			noCfg.Shield = false
			plain := env.NewSingle(b, noCfg, 1)
			row, _ := exactRow("shield", b, "No shield (pure chance)", "exact", plain, make([]int, plain.NumStates()))
			c.out.AddRow(row)
			// Simple rule: use the shield on the first snake.
			rule := make([]int, ns)
			for s := range rule {
				pos, roll, sh := model.Decode(s)
				if sh == 1 && pos+roll <= b.N && b.IsSnake(pos+roll) {
					rule[s] = 1
				}
			}
			row, _ = exactRow("shield", b, "Rule: shield on first snake", "exact", model, rule)
			u, bl, _ := shieldStats(b, cfg, rule, games)
			row.Extra["shield_used"], row.Extra["blocked_len"] = u, bl
			row.Extra["mean_snake_len"] = meanSnakeLen(b)
			c.out.AddRow(row)
			vi := plan.ValueIteration(model, 0.99)
			row, _ = exactRow("shield", b, "Value Iteration (best policy)", "exact", model, vi.Policy)
			u, bl, _ = shieldStats(b, cfg, vi.Policy, games)
			row.Extra["shield_used"], row.Extra["blocked_len"] = u, bl
			row.Extra["mean_snake_len"] = meanSnakeLen(b)
			c.out.AddRow(row)
			addShieldUse(use, b, cfg, "Value Iteration", vi.Policy, games)
			addShieldUse(use, b, cfg, "Rule: first snake", rule, games)
			// The same game, but the goal is "fewest moves" (every move costs 1).
			// With spec rewards a snake can lead to more ladders (+20 each),
			// so the two goals may block different snakes.
			stepCfg := cfg
			stepCfg.Rewards = env.RewardsByName("step", 0.99)
			stepModel := env.NewSingle(b, stepCfg, 1)
			fast := plan.ValueIteration(stepModel, 1)
			row, _ = exactRow("shield", b, "Value Iteration (fewest moves)", "exact", model, fast.Policy)
			u, bl, _ = shieldStats(b, cfg, fast.Policy, games)
			row.Extra["shield_used"], row.Extra["blocked_len"] = u, bl
			row.Extra["mean_snake_len"] = meanSnakeLen(b)
			c.out.AddRow(row)
			addShieldUse(use, b, cfg, "Value Iteration (fewest moves)", fast.Policy, games)
		}
		algo := rl.PrettyName(g[0].Spec.Algo)
		res := results(g)
		c.out.AddCurve("shield", b.Name, algo, "", "train", Curve(res, 300))
		c.out.AddCurve("shield", b.Name, algo, "", "eval", EvalCurve(res))
		row := Summarize("shield", b.Name, algo, "", res)
		var ln, win, ret, used, blk []float64
		for i, r := range g {
			pol := GreedyPolicy(r.L, ns)
			ch := plan.EvalPolicy(model, pol, 10*b.N)
			ln, win, ret = append(ln, ch.ExpLen), append(win, ch.WinProb), append(ret, ch.ExpReturn)
			u, bl, _ := shieldStats(b, cfg, pol, games)
			used, blk = append(used, u), append(blk, bl)
			if i == 0 {
				addShieldUse(use, b, cfg, algo, pol, games)
			}
		}
		row.Extra["exact_len"], _ = meanSD(ln)
		row.Extra["exact_win"], _ = meanSD(win)
		row.Extra["exact_return"], _ = meanSD(ret)
		row.Extra["shield_used"], _ = meanSD(used)
		row.Extra["blocked_len"], _ = meanSD(blk)
		row.Extra["mean_snake_len"] = meanSnakeLen(b)
		c.out.AddRow(row)
	}
}

// addShieldUse counts which snakes the shield blocks.
func addShieldUse(t *Table, b *board.Board, cfg env.Config, name string, pol []int, games int) {
	e := env.NewSingle(b, cfg, 4242)
	count := map[int]float64{}
	for g := 0; g < games; g++ {
		_, steps := train.Play(e, func(o rl.Obs) int { return pol[o.S] }, 10*b.N, false, nil)
		for _, s := range steps {
			if s.Info.Event == env.Blocked {
				count[s.Info.Target]++
			}
		}
	}
	for _, sn := range b.Snakes() {
		t.Add(b.Name, name, sn.From, sn.Len(), count[sn.From]/float64(games))
	}
}
