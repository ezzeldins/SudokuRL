// Package experiment runs all the tests for the report.
// It writes CSV and JSON files to the results folder.
package experiment

import (
	"fmt"
	"math"
	"runtime"
	"sort"
	"sync"

	"github.com/ezzeldins/SudokuRL/internal/board"
	"github.com/ezzeldins/SudokuRL/internal/env"
	"github.com/ezzeldins/SudokuRL/internal/rl"
	"github.com/ezzeldins/SudokuRL/internal/rl/dqn"
	"github.com/ezzeldins/SudokuRL/internal/train"
)

// RunSpec says how to train one agent.
type RunSpec struct {
	Board    *board.Board
	Algo     string // qlearning, sarsa, expsarsa, mc, doubleq, random, dqn, dqn-onehot
	Episodes int
	Seed     uint64
	Mode     string // choose or random
	Pass     bool   // random mode: the agent may pass
	Shield   bool   // random mode: the agent has one shield
	Reward   string // name of the reward table
	Label    string // a name for grouping results

	Params    rl.Params   // zero value = default
	DQN       *dqn.Config // nil = default
	Eps       rl.Schedule // nil = from 1 to 0.01
	MaxSteps  int         // 0 = 10 * N
	EvalEvery int         // 0 = about 100 tests
	EvalRuns  int         // 0 = 1 for fixed games, 300 for random dice

	// Optional: make your own game (for example a changing board).
	MakeEnv  func(seed uint64) env.Env
	MakeEval func(seed uint64) env.Env
	Full     *bool // need 100% wins to converge (default: true in choose mode)
	OnEp     func(ep int, l rl.Learner, st train.EpisodeStat)
}

func (s *RunSpec) fill() {
	if s.Mode == "" {
		s.Mode = "choose"
	}
	if s.Reward == "" {
		s.Reward = "spec"
	}
	if s.Params == (rl.Params{}) {
		s.Params = rl.DefaultParams()
	}
	s.Params.Seed = s.Seed*1000 + 1
	if s.Eps == nil {
		s.Eps = rl.ExpDecay(1, 0.01, 0.6)
	}
	if s.MaxSteps == 0 {
		s.MaxSteps = 10 * s.Board.N
	}
	if s.EvalEvery == 0 {
		s.EvalEvery = max(1, s.Episodes/100)
	}
	if s.EvalRuns == 0 {
		s.EvalRuns = 1
		if s.Mode == "random" || s.Algo == "random" {
			s.EvalRuns = 300
		}
	}
}

// EnvConfig gives the game settings for a spec.
func (s RunSpec) EnvConfig() env.Config {
	c := env.Config{Rewards: env.RewardsByName(s.Reward, s.Params.Gamma)}
	if s.Mode == "random" {
		c.Mode = env.Random
		c.AllowPass = s.Pass
		c.Shield = s.Shield
	}
	if s.Algo == "dqn-onehot" {
		c.Feat = env.FeatOneHot
	}
	return c
}

func (s RunSpec) makeEnv(seed uint64) env.Env {
	if s.MakeEnv != nil {
		return s.MakeEnv(seed)
	}
	return env.NewSingle(s.Board, s.EnvConfig(), seed)
}

// NewLearner makes an agent for a game.
func NewLearner(algo string, e env.Env, p rl.Params, dc *dqn.Config) (rl.Learner, bool, error) {
	switch algo {
	case "dqn", "dqn-onehot":
		fe, ok := e.(env.FeatureEnv)
		if !ok {
			return nil, false, fmt.Errorf("DQN needs a game with features")
		}
		c := dqn.DefaultConfig()
		if dc != nil {
			c = *dc
		}
		c.Seed = p.Seed
		c.Gamma = p.Gamma
		d := dqn.New(fe.FeatureDim(), e.NumActions(), c)
		if algo == "dqn-onehot" {
			d.SetLabel("DQN (one-hot)")
		}
		return d, true, nil
	}
	l, err := rl.NewTabular(algo, e.NumStates(), e.NumActions(), p)
	return l, false, err
}

// TrainOne trains one agent.
func TrainOne(s RunSpec) (train.Result, error) {
	r, _, _, err := TrainFull(s)
	return r, err
}

// TrainFull trains one agent and also gives the agent and the game.
func TrainFull(s RunSpec) (train.Result, rl.Learner, env.Env, error) {
	s.fill()
	e := s.makeEnv(s.Seed*7 + 3)
	l, feat, err := NewLearner(s.Algo, e, s.Params, s.DQN)
	if err != nil {
		return train.Result{}, nil, nil, err
	}
	mkEval := s.MakeEval
	if mkEval == nil {
		mkEval = s.makeEnv
	}
	full := s.Mode == "choose"
	if s.Full != nil {
		full = *s.Full
	}
	cfg := train.Config{
		Episodes: s.Episodes, MaxSteps: s.MaxSteps, Eps: s.Eps,
		EvalEvery: s.EvalEvery, EvalRuns: s.EvalRuns, EvalSeed: 424242,
		MakeEval: mkEval, NeedFeat: feat, FullSuccess: full,
	}
	if s.Algo == "random" {
		cfg.Eps = nil
	}
	if s.OnEp != nil {
		cfg.OnEpisode = func(ep int, st train.EpisodeStat) bool { s.OnEp(ep, l, st); return true }
	}
	res := train.Run(e, l, cfg)
	return res, l, e, nil
}

// parallel runs jobs on all CPU cores.
func parallel(jobs []func()) {
	ch := make(chan func())
	var wg sync.WaitGroup
	for w := 0; w < runtime.NumCPU(); w++ {
		wg.Add(1)
		go func() {
			defer wg.Done()
			for j := range ch {
				j()
			}
		}()
	}
	for _, j := range jobs {
		ch <- j
	}
	close(ch)
	wg.Wait()
}

// ---------- Aggregation over seeds ----------

// Point is one point of a learning curve (mean over seeds).
type Point struct {
	Episode            int
	Reward, RewardSD   float64
	Moves, MovesSD     float64
	Success, SuccessSD float64
	Eps                float64
}

// Curve aggregates training episodes in bins, then takes mean and SD over seeds.
func Curve(results []train.Result, bins int) []Point {
	if len(results) == 0 {
		return nil
	}
	n := len(results[0].Episodes)
	for _, r := range results {
		n = min(n, len(r.Episodes))
	}
	bin := max(1, n/max(1, bins))
	var pts []Point
	for start := 0; start < n; start += bin {
		end := min(n, start+bin)
		var rw, mv, sc, ep []float64
		for _, r := range results {
			a, b, c, d := 0.0, 0.0, 0.0, 0.0
			for _, st := range r.Episodes[start:end] {
				a += st.Reward
				b += float64(st.Moves)
				c += b2f(st.Success)
				d += st.Eps
			}
			k := float64(end - start)
			rw, mv, sc, ep = append(rw, a/k), append(mv, b/k), append(sc, c/k), append(ep, d/k)
		}
		p := Point{Episode: end}
		p.Reward, p.RewardSD = meanSD(rw)
		p.Moves, p.MovesSD = meanSD(mv)
		p.Success, p.SuccessSD = meanSD(sc)
		p.Eps, _ = meanSD(ep)
		pts = append(pts, p)
	}
	return pts
}

// EvalCurve gives mean and SD of the greedy tests over seeds.
func EvalCurve(results []train.Result) []Point {
	if len(results) == 0 {
		return nil
	}
	n := len(results[0].Evals)
	for _, r := range results {
		n = min(n, len(r.Evals))
	}
	var pts []Point
	for i := 0; i < n; i++ {
		var rw, mv, sc []float64
		for _, r := range results {
			e := r.Evals[i]
			rw, mv, sc = append(rw, e.Reward), append(mv, e.Moves), append(sc, e.Success)
		}
		p := Point{Episode: results[0].Evals[i].Episode}
		p.Reward, p.RewardSD = meanSD(rw)
		p.Moves, p.MovesSD = meanSD(mv)
		p.Success, p.SuccessSD = meanSD(sc)
		pts = append(pts, p)
	}
	return pts
}

// Row is one line of a result table.
type Row struct {
	Suite        string             `json:"suite"`
	Board        string             `json:"board"`
	Algo         string             `json:"algo"`
	Variant      string             `json:"variant,omitempty"`
	Seeds        int                `json:"seeds"`
	Episodes     int                `json:"episodes"`
	Success      float64            `json:"success"`
	SuccessSD    float64            `json:"success_sd"`
	Moves        float64            `json:"moves"`
	MovesSD      float64            `json:"moves_sd"`
	Reward       float64            `json:"reward"`
	RewardSD     float64            `json:"reward_sd"`
	Conv         float64            `json:"conv"` // mean convergence episode (converged seeds only)
	ConvSD       float64            `json:"conv_sd"`
	ConvN        int                `json:"conv_n"`        // how many seeds converged
	TrainMoves   float64            `json:"train_moves"`   // mean moves per training episode
	TrainReward  float64            `json:"train_reward"`  // mean reward per training episode
	TrainSuccess float64            `json:"train_success"` // part of training episodes that reached the goal
	Seconds      float64            `json:"seconds"`
	Extra        map[string]float64 `json:"extra,omitempty"`
}

// Summarize makes one row from many seeds.
func Summarize(suite, boardName, algo, variant string, results []train.Result) Row {
	row := Row{Suite: suite, Board: boardName, Algo: algo, Variant: variant, Seeds: len(results), Extra: map[string]float64{}}
	var sc, mv, rw, cv, tm, tr, ts, secs []float64
	for _, r := range results {
		row.Episodes = len(r.Episodes)
		sc, mv, rw = append(sc, r.Final.Success), append(mv, r.Final.Moves), append(rw, r.Final.Reward)
		if r.ConvergedAt >= 0 {
			cv = append(cv, float64(r.ConvergedAt))
		}
		a, b, c := 0.0, 0.0, 0.0
		for _, st := range r.Episodes {
			a += float64(st.Moves)
			b += st.Reward
			c += b2f(st.Success)
		}
		k := float64(max(1, len(r.Episodes)))
		tm, tr, ts = append(tm, a/k), append(tr, b/k), append(ts, c/k)
		secs = append(secs, r.Seconds)
	}
	row.Success, row.SuccessSD = meanSD(sc)
	row.Moves, row.MovesSD = meanSD(mv)
	row.Reward, row.RewardSD = meanSD(rw)
	row.ConvN = len(cv)
	row.Conv, row.ConvSD = meanSD(cv)
	if len(cv) == 0 {
		row.Conv = -1
	}
	row.TrainMoves, _ = meanSD(tm)
	row.TrainReward, _ = meanSD(tr)
	row.TrainSuccess, _ = meanSD(ts)
	row.Seconds, _ = meanSD(secs)
	return row
}

func meanSD(x []float64) (float64, float64) {
	if len(x) == 0 {
		return 0, 0
	}
	m := 0.0
	for _, v := range x {
		m += v
	}
	m /= float64(len(x))
	if len(x) < 2 {
		return m, 0
	}
	ss := 0.0
	for _, v := range x {
		ss += (v - m) * (v - m)
	}
	return m, math.Sqrt(ss / float64(len(x)-1))
}

func b2f(b bool) float64 {
	if b {
		return 1
	}
	return 0
}

// sortRows keeps a stable order in the output.
func sortRows(rows []Row) {
	sort.SliceStable(rows, func(i, j int) bool {
		if rows[i].Suite != rows[j].Suite {
			return rows[i].Suite < rows[j].Suite
		}
		return false
	})
}

// GreedyPolicy reads the greedy action of every state from a learner.
// It only works for table agents.
func GreedyPolicy(l rl.Learner, ns int) []int {
	pol := make([]int, ns)
	if t, ok := l.(rl.Tabular); ok {
		q := t.QTable()
		for s := range pol {
			best := 0
			for a := range q[s] {
				if q[s][a] > q[s][best] {
					best = a
				}
			}
			pol[s] = best
		}
	}
	return pol
}
