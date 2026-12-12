package experiment

import (
	"fmt"
	"strings"
	"time"

	"github.com/ezzeldins/SudokuRL/internal/board"
	"github.com/ezzeldins/SudokuRL/internal/env"
	"github.com/ezzeldins/SudokuRL/internal/plan"
	"github.com/ezzeldins/SudokuRL/internal/rl"
	"github.com/ezzeldins/SudokuRL/internal/train"
)

// SuiteNames lists all experiment groups.
var SuiteNames = []string{"core", "qvs", "stoch", "shield", "dynamic", "versus", "dqn", "rewards", "sweeps"}

type ctx struct {
	out   *Out
	quick bool
}

// n picks the full or the quick number.
func (c ctx) n(full, quick int) int {
	if c.quick {
		return quick
	}
	return full
}

// RunSuites runs the chosen suites and writes the files.
func RunSuites(list, dir string, quick bool) error {
	names := SuiteNames
	if list != "all" {
		names = strings.Split(list, ",")
	}
	c := ctx{out: NewOut(dir), quick: quick}
	funcs := map[string]func(ctx){
		"core": suiteCore, "qvs": suiteQvS, "stoch": suiteStoch, "shield": suiteShield,
		"dynamic": suiteDynamic, "versus": suiteVersus, "dqn": suiteDQN,
		"rewards": suiteRewards, "sweeps": suiteSweeps,
	}
	for _, name := range names {
		f, ok := funcs[name]
		if !ok {
			return fmt.Errorf("unknown suite %q", name)
		}
		t := time.Now()
		fmt.Printf("== %s ...\n", name)
		f(c)
		fmt.Printf("   done in %.1fs\n", time.Since(t).Seconds())
		if err := c.out.Flush(); err != nil {
			return err
		}
	}
	fmt.Printf("Results are in %s/ (summary.md has the tables)\n", dir)
	return nil
}

// run is the result of one training run.
type run struct {
	Spec RunSpec
	Res  train.Result
	L    rl.Learner
	E    env.Env
}

// runMany trains all specs in parallel. The order of results is the order of specs.
func runMany(specs []RunSpec) []run {
	out := make([]run, len(specs))
	jobs := make([]func(), len(specs))
	for i := range specs {
		jobs[i] = func() {
			r, l, e, err := TrainFull(specs[i])
			if err != nil {
				panic(err)
			}
			out[i] = run{Spec: specs[i], Res: r, L: l, E: e}
		}
	}
	parallel(jobs)
	return out
}

func results(rs []run) []train.Result {
	out := make([]train.Result, len(rs))
	for i, r := range rs {
		out[i] = r.Res
	}
	return out
}

// group splits runs by a key, keeping the first-seen order of keys.
func group(rs []run, key func(run) string) ([]string, map[string][]run) {
	var keys []string
	m := map[string][]run{}
	for _, r := range rs {
		k := key(r)
		if _, ok := m[k]; !ok {
			keys = append(keys, k)
		}
		m[k] = append(m[k], r)
	}
	return keys, m
}

// stableAt gives the first test episode after which ok is true for every later test.
// It gives -1 if ok is false for the last test.
func stableAt(evals []train.EvalStat, ok func(train.EvalStat) bool) int {
	at := -1
	for i := len(evals) - 1; i >= 0; i-- {
		if !ok(evals[i]) {
			break
		}
		at = evals[i].Episode
	}
	return at
}

// pathOf plays one greedy game and gives the squares it visits.
func pathOf(e env.Env, policy func(rl.Obs) int, maxSteps int, feat bool) ([]int, train.EpisodeStat) {
	squares := []int{1}
	st, _ := train.Play(e, policy, maxSteps, feat, func(s env.Step) { squares = append(squares, s.Info.To) })
	return squares, st
}

// bfsPolicy follows the BFS shortest path on a board.
func bfsPolicy(b *board.Board) func(rl.Obs) int {
	dist := b.Distances()
	return func(o rl.Obs) int {
		a := b.BFSAction(o.S, dist)
		if a == 0 {
			return 0
		}
		return a - 1
	}
}

// addBaselines adds rows for BFS and value iteration on a fixed board.
func addBaselines(c ctx, suite string, b *board.Board, rewardName string) (bfsMoves int, viMoves int, viReturn float64) {
	e := env.NewSingle(b, env.Config{Mode: env.Choose, Rewards: env.RewardsByName(rewardName, 0.99)}, 1)
	sq, st := pathOf(e, bfsPolicy(b), 10*b.N, false)
	c.out.AddPath(b.Name, "bfs", sq)
	c.out.AddRow(Row{Suite: suite, Board: b.Name, Algo: "BFS (shortest path)", Variant: rewardName,
		Success: b2f(st.Success), Moves: float64(st.Moves), Reward: st.Reward, Conv: -1})
	vi := plan.ValueIteration(e, 0.99)
	sq, st2 := pathOf(e, func(o rl.Obs) int { return vi.Policy[o.S] }, 10*b.N, false)
	c.out.AddPath(b.Name, "vi", sq)
	c.out.AddRow(Row{Suite: suite, Board: b.Name, Algo: "Value Iteration (best return)", Variant: rewardName,
		Success: b2f(st2.Success), Moves: float64(st2.Moves), Reward: st2.Reward, Conv: -1})
	return st.Moves, st2.Moves, st2.Reward
}

var coreEpisodes = map[string]int{"B30": 1500, "B50": 2500, "B100": 4000}

func presets() []*board.Board {
	var bs []*board.Board
	for _, n := range board.PresetNames {
		b, _ := board.Preset(n)
		bs = append(bs, b)
	}
	return bs
}

// ---------- core ----------

func suiteCore(c ctx) {
	algos := append(append([]string{}, rl.TabularNames...), "random")
	seeds := c.n(10, 3)
	var specs []RunSpec
	for _, b := range presets() {
		c.out.AddBoard(b)
		for _, a := range algos {
			for s := 1; s <= seeds; s++ {
				specs = append(specs, RunSpec{Board: b, Algo: a, Episodes: c.n(coreEpisodes[b.Name], coreEpisodes[b.Name]/3),
					Seed: uint64(s), EvalEvery: 5})
			}
		}
	}
	rs := runMany(specs)
	keys, groups := group(rs, func(r run) string { return r.Spec.Board.Name + "|" + r.Spec.Algo })
	done := map[string]bool{}
	for _, k := range keys {
		g := groups[k]
		b := g[0].Spec.Board
		if !done[b.Name] {
			done[b.Name] = true
			addBaselines(c, "core", b, "spec")
		}
		bfs := b.Distances()[1]
		e := env.NewSingle(b, env.Config{Mode: env.Choose, Rewards: env.SpecRewards()}, 1)
		vi := plan.ValueIteration(e, 0.99)
		_, viSt := pathOf(e, func(o rl.Obs) int { return vi.Policy[o.S] }, 10*b.N, false)
		algo := rl.PrettyName(g[0].Spec.Algo)
		res := results(g)
		c.out.AddCurve("core", b.Name, algo, "", "train", Curve(res, 300))
		c.out.AddCurve("core", b.Name, algo, "", "eval", EvalCurve(res))
		row := Summarize("core", b.Name, algo, "", res)
		row.Extra["bfs_moves"] = float64(bfs)
		if g[0].Spec.Algo == "random" {
			row.Conv, row.ConvN = -1, 0
		} else {
			// How many seeds learned the BFS path, and how many the best-return path.
			nb, nv := 0.0, 0.0
			var eps []float64
			for i, r := range g {
				sq, st := pathOf(e, r.L.Greedy, 10*b.N, false)
				if i == 0 {
					c.out.AddPath(b.Name, "learned_"+g[0].Spec.Algo, sq)
				}
				if st.Success && st.Moves == bfs {
					nb++
				}
				if st.Success && st.Reward >= viSt.Reward-1e-9 {
					nv++
				}
				at := stableAt(r.Res.Evals, func(ev train.EvalStat) bool { return ev.Success == 1 && ev.Reward >= viSt.Reward-1e-9 })
				if at >= 0 {
					eps = append(eps, float64(at))
				}
			}
			row.Extra["seeds_bfs_path"] = nb / float64(len(g))
			row.Extra["seeds_best_return"] = nv / float64(len(g))
			// Part of the seeds that play the best game, at each test.
			// This is our "success rate" curve: in choose mode every game reaches the goal.
			n := len(g[0].Res.Evals)
			for _, r := range g {
				n = min(n, len(r.Res.Evals))
			}
			pts := make([]Point, n)
			for i := 0; i < n; i++ {
				k := 0.0
				for _, r := range g {
					ev := r.Res.Evals[i]
					if ev.Success == 1 && ev.Reward >= viSt.Reward-1e-9 {
						k++
					}
				}
				pts[i] = Point{Episode: g[0].Res.Evals[i].Episode, Success: k / float64(len(g))}
			}
			c.out.AddCurve("core", b.Name, algo, "", "optimal", pts)
			if len(eps) > 0 {
				m, _ := meanSD(eps)
				row.Extra["ep_to_optimal"] = m
			}
		}
		c.out.AddRow(row)
	}
}

// ---------- Q-Learning vs SARSA ----------

// snakeRisk is the mean chance, along a path, that one random action lands on a snake.
func snakeRisk(b *board.Board, squares []int) float64 {
	if len(squares) < 2 {
		return 0
	}
	tot := 0.0
	for _, s := range squares[:len(squares)-1] {
		hit := 0
		for d := 1; d <= 6; d++ {
			if s+d <= b.N && b.IsSnake(s+d) {
				hit++
			}
		}
		tot += float64(hit) / 6
	}
	return tot / float64(len(squares)-1)
}

func suiteQvS(c ctx) {
	seeds := c.n(10, 3)
	algos := []string{"qlearning", "sarsa", "expsarsa"}
	var specs []RunSpec
	for _, b := range presets() {
		for _, eps := range []float64{0.1, 0.25} {
			for _, a := range algos {
				for s := 1; s <= seeds; s++ {
					specs = append(specs, RunSpec{Board: b, Algo: a, Episodes: c.n(coreEpisodes[b.Name], coreEpisodes[b.Name]/3),
						Seed: uint64(s), Eps: rl.Constant(eps), EvalEvery: 5, Params: rl.Params{Alpha: 0.1, Gamma: 0.99, Epsilon: eps}})
				}
			}
		}
	}
	rs := runMany(specs)
	keys, groups := group(rs, func(r run) string {
		return fmt.Sprintf("%s|%s|%.2f", r.Spec.Board.Name, r.Spec.Algo, r.Spec.Params.Epsilon)
	})
	for _, k := range keys {
		g := groups[k]
		b := g[0].Spec.Board
		variant := fmt.Sprintf("eps=%.2f", g[0].Spec.Params.Epsilon)
		algo := rl.PrettyName(g[0].Spec.Algo)
		res := results(g)
		c.out.AddCurve("qvs", b.Name, algo, variant, "train", Curve(res, 300))
		c.out.AddCurve("qvs", b.Name, algo, variant, "eval", EvalCurve(res))
		row := Summarize("qvs", b.Name, algo, variant, res)
		e := env.NewSingle(b, env.Config{Mode: env.Choose, Rewards: env.SpecRewards()}, 1)
		var risk, lastHalf, snakes []float64
		for i, r := range g {
			sq, _ := pathOf(e, r.L.Greedy, 10*b.N, false)
			risk = append(risk, snakeRisk(b, sq))
			if i == 0 {
				c.out.AddPath(b.Name, fmt.Sprintf("qvs_%s_%s", g[0].Spec.Algo, variant), sq)
			}
			h := r.Res.Episodes[len(r.Res.Episodes)/2:]
			sum, sn := 0.0, 0.0
			for _, st := range h {
				sum += st.Reward
				sn += float64(st.Events[env.Snake])
			}
			lastHalf = append(lastHalf, sum/float64(len(h)))
			snakes = append(snakes, sn/float64(len(h)))
		}
		row.Extra["path_snake_risk"], _ = meanSD(risk)
		row.Extra["online_reward_2nd_half"], _ = meanSD(lastHalf)
		row.Extra["snakes_per_ep_2nd_half"], _ = meanSD(snakes)
		row.Extra["bfs_moves"] = float64(b.Distances()[1])
		c.out.AddRow(row)
	}
}

// ---------- Challenge 6: rewards ----------

func suiteRewards(c ctx) {
	seeds := c.n(10, 3)
	b50, _ := board.Preset("B50")
	b100, _ := board.Preset("B100")
	loop := board.LoopBoard()
	trap := TrapBoard()
	c.out.AddBoard(loop)
	c.out.AddBoard(trap)
	eps := map[string]int{"B50": 2500, "B100": 4000, "LOOP50": 2500, "TRAP200": 6000}
	var specs []RunSpec
	for _, b := range []*board.Board{loop, b50, b100, trap} {
		for _, rw := range env.RewardNames {
			for s := 1; s <= seeds; s++ {
				specs = append(specs, RunSpec{Board: b, Algo: "qlearning", Episodes: c.n(eps[b.Name], eps[b.Name]/3),
					Seed: uint64(s), Reward: rw, EvalEvery: 5})
			}
		}
	}
	rs := runMany(specs)
	loopShare(c)
	keys, groups := group(rs, func(r run) string { return r.Spec.Board.Name + "|" + r.Spec.Reward })
	for _, k := range keys {
		g := groups[k]
		b := g[0].Spec.Board
		rw := g[0].Spec.Reward
		res := results(g)
		c.out.AddCurve("rewards", b.Name, "Q-Learning", rw, "train", Curve(res, 300))
		c.out.AddCurve("rewards", b.Name, "Q-Learning", rw, "eval", EvalCurve(res))
		row := Summarize("rewards", b.Name, "Q-Learning", rw, res)
		bfs := b.Distances()[1]
		// Same yardstick for all reward tables: when is the greedy path as short as BFS?
		var atBFS, ladders, trunc []float64
		nOpt := 0.0
		for _, r := range g {
			if at := stableAt(r.Res.Evals, func(ev train.EvalStat) bool { return ev.Success == 1 && int(ev.Moves) == bfs }); at >= 0 {
				atBFS = append(atBFS, float64(at))
			}
			if r.Res.Final.Success == 1 && int(r.Res.Final.Moves) == bfs {
				nOpt++
			}
			l, t := 0.0, 0.0
			for _, st := range r.Res.Episodes {
				l += float64(st.Events[env.Ladder])
				t += 1 - b2f(st.Success)
			}
			ladders = append(ladders, l/float64(len(r.Res.Episodes)))
			trunc = append(trunc, t/float64(len(r.Res.Episodes)))
		}
		row.Extra["bfs_moves"] = float64(bfs)
		row.Extra["seeds_bfs_path"] = nOpt / float64(len(g))
		if len(atBFS) > 0 {
			row.Extra["ep_to_bfs_path"], _ = meanSD(atBFS)
		}
		row.Extra["ladders_per_ep"], _ = meanSD(ladders)
		row.Extra["truncated_eps"], _ = meanSD(trunc)
		row.Extra["positive_loop"] = b2f(HasPositiveLoop(b, rw))
		// What does the true best policy do with this reward table?
		e := env.NewSingle(b, env.Config{Mode: env.Choose, Rewards: env.RewardsByName(rw, 0.99)}, 1)
		vi := plan.ValueIteration(e, 0.99)
		_, st := pathOf(e, func(o rl.Obs) int { return vi.Policy[o.S] }, 10*b.N, false)
		row.Extra["vi_reaches_goal"] = b2f(st.Success)
		row.Extra["vi_moves"] = float64(st.Moves)
		if st.Success {
			var at []float64
			for _, r := range g {
				// 0.5: the potential reward is not a whole number; two paths with the
				// same moves and the same spec reward can differ by a tiny amount.
				if v := stableAt(r.Res.Evals, func(ev train.EvalStat) bool { return ev.Success == 1 && ev.Reward >= st.Reward-0.5 }); v >= 0 {
					at = append(at, float64(v))
				}
			}
			if len(at) > 0 {
				row.Extra["ep_to_own_optimum"], _ = meanSD(at)
			}
			row.Extra["seeds_own_optimum"] = float64(len(at)) / float64(len(g))
		}
		c.out.AddRow(row)
	}
}

// loopShare counts how many random boards have a positive loop with the spec rewards.
func loopShare(c ctx) {
	count := c.n(300, 60)
	for _, n := range []int{30, 50, 100, 200, 400} {
		k := map[int]int{30: 3, 50: 5, 100: 8, 200: 16, 400: 32}[n]
		hits := make([]bool, count)
		var jobs []func()
		for i := 0; i < count; i++ {
			jobs = append(jobs, func() {
				b := board.Generate("x", board.Options{N: n, Snakes: k, Ladders: k}, 600000+uint64(i)*13)
				hits[i] = HasPositiveLoop(b, "spec")
			})
		}
		parallel(jobs)
		share := 0.0
		for _, h := range hits {
			share += b2f(h)
		}
		share /= float64(count)
		c.out.AddRow(Row{Suite: "loops", Board: fmt.Sprintf("N=%d (%d snakes, %d ladders)", n, k, k), Algo: "random boards",
			Variant: fmt.Sprintf("%d boards", count), Conv: -1, Extra: map[string]float64{"share_with_positive_loop": share}})
	}
}

// ---------- Q11, Q12, Q13 sweeps ----------

func suiteSweeps(c ctx) {
	density(c)
	location(c)
	budget(c)
	size(c)
}

func randomPolicyMoves(b *board.Board) float64 {
	e := env.NewSingle(b, env.Config{Mode: env.Choose, Rewards: env.SpecRewards()}, 99)
	l := rl.NewRandom(e.NumStates(), 6, rl.DefaultParams())
	ev := train.Evaluate(e, l, 300, 10*b.N, false)
	return ev.Moves
}

// loopFreeSet makes n different loop-free boards with one set of options.
// Boards are made in parallel. Each board starts its search from its own seed.
func loopFreeSet(name string, opt board.Options, base uint64, n int) []*board.Board {
	out := make([]*board.Board, n)
	var jobs []func()
	for k := 0; k < n; k++ {
		jobs = append(jobs, func() { out[k] = loopFree(name, opt, base+uint64(k)*100003) })
	}
	parallel(jobs)
	return out
}

// paidLoopShare says how many random boards with these options have a loop that pays (spec rewards).
func paidLoopShare(opt board.Options, base uint64, count int) float64 {
	hits := make([]bool, count)
	var jobs []func()
	for i := 0; i < count; i++ {
		jobs = append(jobs, func() { hits[i] = HasPositiveLoop(board.Generate("x", opt, base+uint64(i)*13), "spec") })
	}
	parallel(jobs)
	n := 0.0
	for _, h := range hits {
		n += b2f(h)
	}
	return n / float64(count)
}

// stepsToConverge adds the moves of all training episodes before convergence.
// This is the real cost of learning: how many dice moves the agent made.
func stepsToConverge(g []run) (float64, float64) {
	var xs []float64
	for _, r := range g {
		if r.Res.ConvergedAt < 0 {
			continue
		}
		t := 0.0
		for i := 0; i < r.Res.ConvergedAt && i < len(r.Res.Episodes); i++ {
			t += float64(r.Res.Episodes[i].Moves)
		}
		xs = append(xs, t)
	}
	return meanSD(xs)
}

// boardSweep trains Q-Learning on a few loop-free boards for each set of options.
// Loop-free means: with the spec rewards no loop pays, so the best policy goes to the goal.
// We also count how many random boards with these options DO have a loop that pays.
func boardSweep(c ctx, suite string, configs []board.Options, labels []string, episodes func(board.Options) int) {
	boardsPer, seeds := c.n(5, 2), c.n(3, 1)
	var specs []RunSpec
	share := map[string]float64{}
	for i, opt := range configs {
		share[labels[i]] = paidLoopShare(opt, 900000+uint64(i)*10007, c.n(200, 40))
		for _, b := range loopFreeSet(labels[i], opt, uint64(7000+1000003*i), boardsPer) {
			for s := 1; s <= seeds; s++ {
				specs = append(specs, RunSpec{Board: b, Algo: "qlearning", Episodes: episodes(opt), Seed: uint64(s), EvalEvery: 5})
			}
		}
	}
	rs := runMany(specs)
	keys, groups := group(rs, func(r run) string { return r.Spec.Board.Name })
	for _, k := range keys {
		g := groups[k]
		res := results(g)
		c.out.AddCurve(suite, k, "Q-Learning", "", "eval", EvalCurve(res))
		row := Summarize(suite, k, "Q-Learning", "", res)
		var bfs, rnd []float64
		seen := map[*board.Board]bool{}
		for _, r := range g {
			if !seen[r.Spec.Board] {
				seen[r.Spec.Board] = true
				bfs = append(bfs, float64(r.Spec.Board.Distances()[1]))
				rnd = append(rnd, randomPolicyMoves(r.Spec.Board))
			}
		}
		row.Extra["n"] = float64(g[0].Spec.Board.N)
		row.Extra["bfs_moves"], _ = meanSD(bfs)
		row.Extra["random_moves"], _ = meanSD(rnd)
		row.Extra["steps_to_conv"], row.Extra["steps_to_conv_sd"] = stepsToConverge(g)
		row.Extra["paid_loop_share"] = share[k]
		row.Extra["boards"] = float64(len(seen))
		c.out.AddRow(row)
	}
}

func density(c ctx) {
	pairs := [][2]int{{0, 0}, {4, 4}, {8, 8}, {12, 12}, {16, 16}, {8, 0}, {16, 0}, {0, 8}, {0, 16}}
	var opts []board.Options
	var labels []string
	for _, p := range pairs {
		opts = append(opts, board.Options{N: 100, Snakes: p[0], Ladders: p[1]})
		labels = append(labels, fmt.Sprintf("S%d-L%d", p[0], p[1]))
	}
	boardSweep(c, "density", opts, labels, func(board.Options) int { return c.n(4000, 1500) })
}

func location(c ctx) {
	opts := []board.Options{
		{N: 100, Snakes: 8, Ladders: 8, SnakeLo: 0.05, SnakeHi: 0.4},
		{N: 100, Snakes: 8, Ladders: 8, SnakeLo: 0.3, SnakeHi: 0.7},
		{N: 100, Snakes: 8, Ladders: 8, SnakeLo: 0.6, SnakeHi: 0.99},
	}
	boardSweep(c, "location", opts, []string{"snakes-near-start", "snakes-middle", "snakes-near-goal"},
		func(board.Options) int { return c.n(4000, 1500) })
}

func budget(c ctx) {
	b, _ := board.Preset("B100")
	seeds := c.n(10, 3)
	budgets := []int{10, 20, 30, 50, 100, 200, 400, 800, 1600, 3200}
	var specs []RunSpec
	for _, a := range []string{"qlearning", "sarsa", "expsarsa"} {
		for _, n := range budgets {
			for s := 1; s <= seeds; s++ {
				specs = append(specs, RunSpec{Board: b, Algo: a, Episodes: n, Seed: uint64(s), EvalEvery: max(1, n/20)})
			}
		}
	}
	rs := runMany(specs)
	keys, groups := group(rs, func(r run) string { return fmt.Sprintf("%s|%06d", r.Spec.Algo, r.Spec.Episodes) })
	bfs := b.Distances()[1]
	be := env.NewSingle(b, env.Config{Mode: env.Choose, Rewards: env.SpecRewards()}, 1)
	bvi := plan.ValueIteration(be, 0.99)
	_, bestSt := pathOf(be, func(o rl.Obs) int { return bvi.Policy[o.S] }, 10*b.N, false)
	t := c.out.Table("budget", "algo", "episodes", "success", "moves", "moves_sd", "ratio_to_bfs", "seeds_bfs_path", "seeds_best_return")
	for _, k := range keys {
		g := groups[k]
		row := Summarize("budget", b.Name, rl.PrettyName(g[0].Spec.Algo), fmt.Sprintf("%d episodes", g[0].Spec.Episodes), results(g))
		nb, nv := 0.0, 0.0
		for _, r := range g {
			if r.Res.Final.Success == 1 && int(r.Res.Final.Moves) == bfs {
				nb++
			}
			if r.Res.Final.Success == 1 && r.Res.Final.Reward >= bestSt.Reward-1e-9 {
				nv++
			}
		}
		row.Extra["seeds_bfs_path"] = nb / float64(len(g))
		row.Extra["seeds_best_return"] = nv / float64(len(g))
		row.Extra["bfs_moves"] = float64(bfs)
		c.out.AddRow(row)
		ratio := -1.0
		if row.Success == 1 {
			ratio = row.Moves / float64(bfs)
		}
		t.Add(rl.PrettyName(g[0].Spec.Algo), g[0].Spec.Episodes, row.Success, row.Moves, row.MovesSD, ratio, row.Extra["seeds_bfs_path"], row.Extra["seeds_best_return"])
	}
}

// BigBoard gives the bigger boards used for the size and DQN tests.
// We take the first seed where the spec rewards have no positive loop,
// so the best policy really goes to the goal (see TrapBoard for a board with a loop).
func BigBoard(n int) *board.Board {
	if n <= 100 {
		b, _ := board.Preset(fmt.Sprintf("B%d", n))
		return b
	}
	k := n / 12
	for seed := uint64(n * 100); ; seed++ {
		b := board.Generate(fmt.Sprintf("G%d", n), board.Options{N: n, Snakes: k + k%2, Ladders: k + k%2}, seed)
		if !HasPositiveLoop(b, "spec") {
			return b
		}
	}
}

// TrapBoard is a 200 square board where the spec rewards have a positive loop:
// one long snake jumps over two ladders. A loop gives +20 +20 -20 minus the walking steps.
func TrapBoard() *board.Board {
	for seed := uint64(20020); ; seed++ {
		b := board.Generate("TRAP200", board.Options{N: 200, Snakes: 16, Ladders: 16}, seed)
		if HasPositiveLoop(b, "spec") {
			return b
		}
	}
}

// HasPositiveLoop says if a reward table has a loop with positive reward on a board.
func HasPositiveLoop(b *board.Board, reward string) bool {
	e := env.NewSingle(b, env.Config{Mode: env.Choose, Rewards: env.RewardsByName(reward, 0.99)}, 1)
	return plan.PositiveCycle(e) != nil
}

// size trains on loop-free boards of 30 to 400 squares.
// The number of snakes and ladders grows with N (N/12 of each, even).
func size(c ctx) {
	var opts []board.Options
	var labels []string
	for _, n := range []int{30, 50, 100, 200, 400} {
		k := max(2, n/12)
		k += k % 2
		opts = append(opts, board.Options{N: n, Snakes: k, Ladders: k})
		labels = append(labels, fmt.Sprintf("N%d", n))
	}
	boardSweep(c, "size", opts, labels, func(o board.Options) int { return c.n(20*o.N, 10*o.N) })
}
