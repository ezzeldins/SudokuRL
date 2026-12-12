package experiment

import (
	"fmt"

	"github.com/ezzeldins/SudokuRL/internal/board"
	"github.com/ezzeldins/SudokuRL/internal/env"
	"github.com/ezzeldins/SudokuRL/internal/rl"
	"github.com/ezzeldins/SudokuRL/internal/rl/dqn"
	"github.com/ezzeldins/SudokuRL/internal/train"
)

// ---------- Challenge 3 / Env C: dynamic board ----------

var dynOpt = board.Options{N: 100, Snakes: 8, Ladders: 8}

// loopFree makes a board where the spec rewards have no positive loop.
// On such a board, the best plan is to go to the goal.
func loopFree(name string, opt board.Options, seed uint64) *board.Board {
	for s := seed; ; s++ {
		b := board.Generate(name, opt, s)
		if !HasPositiveLoop(b, "spec") {
			return b
		}
	}
}

// boardPool makes n loop-free boards in parallel.
func boardPool(prefix string, n int, base uint64) []*board.Board {
	out := make([]*board.Board, n)
	var jobs []func()
	for i := 0; i < n; i++ {
		jobs = append(jobs, func() { out[i] = loopFree(fmt.Sprintf("%s%d", prefix, i), dynOpt, base+uint64(i)*7919) })
	}
	parallel(jobs)
	return out
}

// heldOut gives boards that are never used in training.
func heldOut(n int) []*board.Board { return boardPool("test", n, 500000) }

// poolStream walks through a pool of boards, a new board every k games.
func poolStream(pool []*board.Board, offset, every int) func(int) *board.Board {
	return func(ep int) *board.Board { return pool[(ep/max(1, every)+offset)%len(pool)] }
}

// dynResult tests a policy on a list of boards.
type dynResult struct {
	success, moves, ratio, reward float64
}

func testOnBoards(list []*board.Board, obs env.ObsKind, policy func(rl.Obs) int, feat bool) dynResult {
	e := env.NewDynamic(dynOpt.N, obs, env.SpecRewards(), env.NewBoardList(list))
	var r dynResult
	var ratios []float64
	for range list {
		st, _ := train.Play(e, policy, 10*dynOpt.N, feat, nil)
		r.reward += st.Reward
		r.moves += float64(st.Moves)
		if st.Success {
			r.success++
			ratios = append(ratios, float64(st.Moves)/float64(e.Board().Distances()[1]))
		}
	}
	n := float64(len(list))
	r.success /= n
	r.moves /= n
	r.reward /= n
	r.ratio, _ = meanSD(ratios)
	return r
}

// rulePolicy is a simple hand rule: take the move that goes the furthest now.
func rulePolicy(e *env.Dynamic) func(rl.Obs) int {
	return func(rl.Obs) int {
		best, bestTo := 0, -1
		for d := 6; d >= 1; d-- {
			to, ev := env.Move(e.Board(), e.Pos(), d, false)
			if ev == env.Goal {
				return d - 1
			}
			if ev != env.Invalid && to > bestTo {
				best, bestTo = d-1, to
			}
		}
		return best
	}
}

func suiteDynamic(c ctx) {
	test := heldOut(100)
	pool := boardPool("train", c.n(2000, 300), 900000)
	seeds := c.n(3, 1)
	no := false
	type agent struct {
		label, algo string
		obs         env.ObsKind
		every       int // new board every this many episodes
		episodes    int
	}
	agents := []agent{
		{"Q-Learning (sees square only)", "qlearning", env.ObsPos, 1, c.n(20000, 4000)},
		{"Q-Learning (sees square only, board changes every 200 ep)", "qlearning", env.ObsPos, 200, c.n(20000, 4000)},
		{"Q-Learning (sees next 6 squares)", "qlearning", env.ObsLocal, 1, c.n(20000, 4000)},
		{"DQN (sees next 6 squares + square)", "dqn", env.ObsLocal, 1, c.n(3000, 500)},
	}
	var specs []RunSpec
	for ai, a := range agents {
		for s := 1; s <= seeds; s++ {
			a := a
			seed := uint64(s)
			specs = append(specs, RunSpec{
				Board: test[0], Algo: a.algo, Episodes: a.episodes, Seed: seed, Label: a.label,
				EvalEvery: max(1, a.episodes/40), EvalRuns: len(test), Full: &no,
				MakeEnv: func(sd uint64) env.Env {
					return env.NewDynamic(dynOpt.N, a.obs, env.SpecRewards(), poolStream(pool, int(seed)*389+ai*97, a.every))
				},
				MakeEval: func(uint64) env.Env {
					return env.NewDynamic(dynOpt.N, a.obs, env.SpecRewards(), env.NewBoardList(test))
				},
			})
		}
	}
	rs := runMany(specs)
	keys, groups := group(rs, func(r run) string { return r.Spec.Label })
	addDyn := func(label string, d dynResult) {
		row := Row{Suite: "dynamic", Board: "100 unseen boards", Algo: label, Conv: -1,
			Success: d.success, Moves: d.moves, Reward: d.reward, Extra: map[string]float64{"moves_vs_bfs": d.ratio}}
		c.out.AddRow(row)
	}
	// Baselines.
	{
		var mv, rw []float64
		for _, b := range test {
			e := env.NewSingle(b, env.Config{Mode: env.Choose, Rewards: env.SpecRewards()}, 1)
			_, st := pathOf(e, bfsPolicy(b), 10*b.N, false)
			mv, rw = append(mv, float64(st.Moves)), append(rw, st.Reward)
		}
		m, _ := meanSD(mv)
		mr, _ := meanSD(rw)
		c.out.AddRow(Row{Suite: "dynamic", Board: "100 unseen boards", Algo: "BFS on each board (knows the board)", Conv: -1,
			Success: 1, Moves: m, Reward: mr, Extra: map[string]float64{"moves_vs_bfs": 1}})
		rnd := rl.NewRandom(1, 6, rl.DefaultParams())
		addDyn("Random policy", testOnBoards(test, env.ObsPos, rnd.Greedy, false))
		ruleEnv := env.NewDynamic(dynOpt.N, env.ObsPos, env.SpecRewards(), env.NewBoardList(test))
		pol := rulePolicy(ruleEnv)
		var r dynResult
		var ratios []float64
		for range test {
			st, _ := train.Play(ruleEnv, pol, 10*dynOpt.N, false, nil)
			r.moves += float64(st.Moves)
			r.reward += st.Reward
			if st.Success {
				r.success++
				ratios = append(ratios, float64(st.Moves)/float64(ruleEnv.Board().Distances()[1]))
			}
		}
		n := float64(len(test))
		r.success, r.moves, r.reward = r.success/n, r.moves/n, r.reward/n
		r.ratio, _ = meanSD(ratios)
		addDyn("Rule: go furthest now", r)
	}
	for _, k := range keys {
		g := groups[k]
		res := results(g)
		c.out.AddCurve("dynamic", "unseen", k, "", "train", Curve(res, 200))
		c.out.AddCurve("dynamic", "unseen", k, "", "eval", EvalCurve(res))
		row := Summarize("dynamic", "100 unseen boards", k, "", res)
		var ratio []float64
		for _, r := range g {
			obs := env.ObsPos
			if de, ok := r.E.(*env.Dynamic); ok {
				obs = de.Obs
			}
			d := testOnBoards(test, obs, r.L.Greedy, r.Spec.Algo == "dqn")
			ratio = append(ratio, d.ratio)
		}
		row.Extra["moves_vs_bfs"], _ = meanSD(ratio)
		c.out.AddRow(row)
	}
	adapt(c)
}

// adapt: learn board A, then the board changes to B.
// We compare going on with the old Q table (warm) and a new table (scratch).
func adapt(c ctx) {
	a, _ := board.Preset("B100")
	b := loopFree("B100-new", dynOpt, 777)
	c.out.AddBoard(b)
	seeds := c.n(10, 3)
	nA, nB := c.n(3000, 1000), c.n(3000, 1000)
	type pair struct{ warm, scratch train.Result }
	out := make([]pair, seeds)
	var jobs []func()
	for s := 1; s <= seeds; s++ {
		i := s - 1
		seed := uint64(s)
		jobs = append(jobs, func() {
			mk := func(bd *board.Board) func(uint64) env.Env {
				return func(sd uint64) env.Env {
					return env.NewSingle(bd, env.Config{Mode: env.Choose, Rewards: env.SpecRewards()}, sd)
				}
			}
			p := rl.DefaultParams()
			p.Seed = seed
			warm := rl.NewQLearning(a.N+1, 6, p)
			cfgA := train.Config{Episodes: nA, MaxSteps: 1000, Eps: rl.ExpDecay(1, 0.01, 0.6)}
			train.Run(mk(a)(seed), warm, cfgA)
			cfgB := train.Config{Episodes: nB, MaxSteps: 1000, Eps: rl.ExpDecay(0.5, 0.01, 0.5),
				EvalEvery: 25, EvalRuns: 1, MakeEval: mk(b), FullSuccess: true}
			out[i].warm = train.Run(mk(b)(seed+50), warm, cfgB)
			p.Seed = seed + 999
			fresh := rl.NewQLearning(b.N+1, 6, p)
			out[i].scratch = train.Run(mk(b)(seed+50), fresh, cfgB)
		})
	}
	parallel(jobs)
	var w, s []train.Result
	for _, p := range out {
		w, s = append(w, p.warm), append(s, p.scratch)
	}
	for _, x := range []struct {
		name string
		rs   []train.Result
	}{{"Warm start (old Q table from board A)", w}, {"From scratch (new Q table)", s}} {
		c.out.AddCurve("adapt", b.Name, x.name, "", "train", Curve(x.rs, 200))
		c.out.AddCurve("adapt", b.Name, x.name, "", "eval", EvalCurve(x.rs))
		row := Summarize("adapt", b.Name, x.name, "", x.rs)
		bfs := b.Distances()[1]
		var at []float64
		for _, r := range x.rs {
			if v := stableAt(r.Evals, func(ev train.EvalStat) bool { return ev.Success == 1 && int(ev.Moves) <= bfs+1 }); v >= 0 {
				at = append(at, float64(v))
			}
		}
		if len(at) > 0 {
			row.Extra["ep_to_near_bfs"], _ = meanSD(at)
		}
		row.Extra["bfs_moves"] = float64(bfs)
		// First test after the switch: how good is the old policy right away?
		var first []float64
		for _, r := range x.rs {
			if len(r.Evals) > 0 {
				first = append(first, r.Evals[0].Success)
			}
		}
		row.Extra["success_at_first_test"], _ = meanSD(first)
		c.out.AddRow(row)
	}
}

// ---------- Challenge 4: two players ----------

func suiteVersus(c ctx) {
	seeds := c.n(5, 2)
	no := false
	b50, _ := board.Preset("B50")
	b100, _ := board.Preset("B100")
	eps := map[string]int{"B50": 30000, "B100": 60000}
	var specs []RunSpec
	for _, b := range []*board.Board{b50, b100} {
		for _, opp := range env.OppKinds {
			for _, a := range []string{"qlearning", "sarsa"} {
				for s := 1; s <= seeds; s++ {
					b, opp := b, opp
					n := c.n(eps[b.Name], eps[b.Name]/5)
					specs = append(specs, RunSpec{Board: b, Algo: a, Episodes: n, Seed: uint64(s), Label: opp.String(),
						EvalEvery: max(1, n/50), EvalRuns: 1000, Full: &no,
						MakeEnv: func(sd uint64) env.Env { return env.NewVersus(b, opp, env.SpecRewards(), sd) },
					})
				}
			}
		}
	}
	rs := runMany(specs)
	keys, groups := group(rs, func(r run) string { return r.Spec.Board.Name + "|" + r.Spec.Label + "|" + r.Spec.Algo })
	done := map[string]bool{}
	games := c.n(5000, 1000)
	for _, k := range keys {
		g := groups[k]
		b := g[0].Spec.Board
		opp := g[0].Spec.Label
		var oppKind env.OppKind
		for _, o := range env.OppKinds {
			if o.String() == opp {
				oppKind = o
			}
		}
		if !done[b.Name+opp] {
			done[b.Name+opp] = true
			// Baselines: a random agent and a BFS racer agent.
			for _, base := range []string{"Random agent", "BFS racer agent"} {
				v := env.NewVersus(b, oppKind, env.SpecRewards(), 31337)
				dist := b.Distances()
				rnd := rl.NewRandom(1, 6, rl.DefaultParams())
				pol := func(o rl.Obs) int {
					if base == "Random agent" {
						return rnd.Greedy(o)
					}
					me, _ := v.Decode(o.S)
					return max(0, b.BFSAction(me, dist)-1)
				}
				wins, moves, capt := versusStats(v, pol, games)
				c.out.AddRow(Row{Suite: "versus", Board: b.Name, Algo: base, Variant: "vs " + opp, Conv: -1,
					Success: wins, Moves: moves, Extra: map[string]float64{"captures_per_game": capt}})
			}
		}
		algo := rl.PrettyName(g[0].Spec.Algo)
		res := results(g)
		c.out.AddCurve("versus", b.Name, algo, "vs "+opp, "eval", EvalCurve(res))
		row := Summarize("versus", b.Name, algo, "vs "+opp, res)
		var capt []float64
		for _, r := range g {
			v := env.NewVersus(b, oppKind, env.SpecRewards(), 31337)
			_, _, cp := versusStats(v, r.L.Greedy, games)
			capt = append(capt, cp)
		}
		row.Extra["captures_per_game"], _ = meanSD(capt)
		c.out.AddRow(row)
	}
}

func versusStats(v *env.Versus, pol func(rl.Obs) int, games int) (wins, moves, captures float64) {
	for g := 0; g < games; g++ {
		st, steps := train.Play(v, pol, 10*v.Board().N, false, nil)
		if st.Success {
			wins++
		}
		moves += float64(st.Moves)
		for _, s := range steps {
			if s.Info.Captured {
				captures++
			}
		}
	}
	n := float64(games)
	return wins / n, moves / n, captures / n
}

// ---------- Challenge 5: DQN ----------

func suiteDQN(c ctx) {
	seeds := c.n(3, 1)
	eps := map[int]int{100: 1500, 200: 2000, 400: 3000}
	var specs []RunSpec
	for _, n := range []int{100, 200, 400} {
		b := BigBoard(n)
		c.out.AddBoard(b)
		for _, a := range []string{"qlearning", "dqn", "dqn-onehot"} {
			for s := 1; s <= seeds; s++ {
				ne := c.n(eps[n], eps[n]/4)
				cfg := dqn.DefaultConfig()
				specs = append(specs, RunSpec{Board: b, Algo: a, Episodes: ne, Seed: uint64(s), EvalEvery: max(1, ne/30), DQN: &cfg})
			}
		}
	}
	rs := runMany(specs)
	keys, groups := group(rs, func(r run) string { return r.Spec.Board.Name + "|" + r.Spec.Algo })
	best := map[string]float64{}
	for _, n := range []int{100, 200, 400} {
		b := BigBoard(n)
		_, _, best[b.Name] = addBaselines(c, "dqn", b, "spec")
	}
	for _, k := range keys {
		g := groups[k]
		b := g[0].Spec.Board
		name := g[0].L.Name()
		res := results(g)
		// How many seeds play the best game (the same reward as value iteration), and from which episode?
		var atBest []float64
		for _, r := range g {
			if v := stableAt(r.Res.Evals, func(ev train.EvalStat) bool { return ev.Success == 1 && ev.Reward >= best[b.Name]-0.5 }); v >= 0 {
				atBest = append(atBest, float64(v))
			}
		}
		c.out.AddCurve("dqn", b.Name, name, "", "train", Curve(res, 200))
		c.out.AddCurve("dqn", b.Name, name, "", "eval", EvalCurve(res))
		row := Summarize("dqn", b.Name, name, "", res)
		bfs := b.Distances()[1]
		row.Extra["bfs_moves"] = float64(bfs)
		var at []float64
		for _, r := range g {
			if v := stableAt(r.Res.Evals, func(ev train.EvalStat) bool {
				return ev.Success == 1 && ev.Moves <= 1.2*float64(bfs)
			}); v >= 0 {
				at = append(at, float64(v))
			}
		}
		if len(at) > 0 {
			row.Extra["ep_to_within_20pct_bfs"], _ = meanSD(at)
		}
		row.Extra["best_reward"] = best[b.Name]
		row.Extra["seeds_best_return"] = float64(len(atBest)) / float64(len(g))
		if len(atBest) > 0 {
			row.Extra["ep_to_best_return"], _ = meanSD(atBest)
		}
		c.out.AddRow(row)
	}
}
