// Package train runs the learning loop and measures the results.
package train

import (
	"math"
	"time"

	"github.com/ezzeldins/SudokuRL/internal/env"
	"github.com/ezzeldins/SudokuRL/internal/rl"
)

// Config sets up training.
type Config struct {
	Episodes  int
	MaxSteps  int         // step limit for one game
	Eps       rl.Schedule // epsilon for each episode
	EvalEvery int         // test the greedy policy every this many episodes (0 = never)
	EvalRuns  int         // games per test
	EvalSeed  uint64
	// MakeEval makes a new game for tests. Tests do not change the training game.
	MakeEval func(seed uint64) env.Env
	// NeedFeat is true when the agent needs feature numbers (DQN).
	NeedFeat bool
	// FullSuccess: for convergence we need 100% wins (true for fixed boards).
	FullSuccess bool
	// OnEpisode is called after each episode. Return false to stop.
	OnEpisode func(ep int, st EpisodeStat) bool
}

// EpisodeStat is about one training game.
type EpisodeStat struct {
	Reward  float64
	Moves   int
	Success bool
	Eps     float64
	Events  [7]int // how many times each event happened (see env.Event)
}

// EvalStat is about a test of the greedy policy.
type EvalStat struct {
	Episode   int
	Success   float64 // part of games won (0 to 1)
	Moves     float64 // mean moves per game
	Reward    float64 // mean total reward per game
	RewardSE  float64 // standard error of Reward
	SuccessSE float64 // standard error of Success
}

// Result is the full result of one training run.
type Result struct {
	Algo        string
	Episodes    []EpisodeStat
	Evals       []EvalStat
	Final       EvalStat
	ConvergedAt int // first episode of the stable end part, -1 = not converged
	Seconds     float64
}

// Obs makes what the agent sees from the game.
func Obs(e env.Env, s int, needFeat bool) rl.Obs {
	o := rl.Obs{S: s}
	if needFeat {
		fe := e.(env.FeatureEnv)
		o.F = make([]float64, fe.FeatureDim())
		fe.Features(o.F)
	}
	return o
}

// Episode plays one training game and lets the agent learn.
func Episode(e env.Env, l rl.Learner, maxSteps int, needFeat bool) EpisodeStat {
	o := Obs(e, e.Reset(), needFeat)
	a := l.Start(o)
	st := EpisodeStat{Eps: l.Epsilon()}
	done := false
	for t := 0; t < maxSteps; t++ {
		step := e.Step(a)
		st.Reward += step.Reward
		st.Moves++
		st.Events[step.Info.Event]++
		o2 := Obs(e, step.State, needFeat)
		a = l.Observe(o, a, step.Reward, o2, step.Done)
		o = o2
		if step.Done {
			done = true
			st.Success = step.Won
			break
		}
	}
	l.End(!done, o)
	return st
}

// Run trains the agent for many episodes.
func Run(e env.Env, l rl.Learner, cfg Config) Result {
	start := time.Now()
	res := Result{Algo: l.Name(), Episodes: make([]EpisodeStat, 0, cfg.Episodes)}
	for ep := 0; ep < cfg.Episodes; ep++ {
		if cfg.Eps != nil {
			l.SetEpsilon(cfg.Eps(ep, cfg.Episodes))
		}
		st := Episode(e, l, cfg.MaxSteps, cfg.NeedFeat)
		res.Episodes = append(res.Episodes, st)
		if cfg.EvalEvery > 0 && cfg.MakeEval != nil && ((ep+1)%cfg.EvalEvery == 0 || ep == cfg.Episodes-1) {
			ev := Evaluate(cfg.MakeEval(cfg.EvalSeed), l, cfg.EvalRuns, cfg.MaxSteps, cfg.NeedFeat)
			ev.Episode = ep + 1
			res.Evals = append(res.Evals, ev)
		}
		if cfg.OnEpisode != nil && !cfg.OnEpisode(ep, st) {
			break
		}
	}
	if len(res.Evals) > 0 {
		res.Final = res.Evals[len(res.Evals)-1]
	}
	res.ConvergedAt = Converged(res.Evals, cfg.FullSuccess)
	res.Seconds = time.Since(start).Seconds()
	return res
}

// Evaluate plays games with the greedy policy (no exploring, no learning).
func Evaluate(e env.Env, l rl.Learner, runs, maxSteps int, needFeat bool) EvalStat {
	runs = max(1, runs)
	var rs, ms, ws []float64
	for i := 0; i < runs; i++ {
		st, _ := Play(e, l.Greedy, maxSteps, needFeat, nil)
		rs = append(rs, st.Reward)
		ms = append(ms, float64(st.Moves))
		ws = append(ws, b2f(st.Success))
	}
	mr, sr := meanSE(rs)
	mm, _ := meanSE(ms)
	mw, sw := meanSE(ws)
	return EvalStat{Success: mw, Moves: mm, Reward: mr, RewardSE: sr, SuccessSE: sw}
}

// Play plays one game with a policy. It does not learn.
// If onStep is not nil, it is called after each step.
func Play(e env.Env, policy func(rl.Obs) int, maxSteps int, needFeat bool, onStep func(env.Step)) (EpisodeStat, []env.Step) {
	o := Obs(e, e.Reset(), needFeat)
	var st EpisodeStat
	var steps []env.Step
	for t := 0; t < maxSteps; t++ {
		step := e.Step(policy(o))
		st.Reward += step.Reward
		st.Moves++
		st.Events[step.Info.Event]++
		if onStep != nil {
			onStep(step)
		}
		steps = append(steps, step)
		if step.Done {
			st.Success = step.Won
			break
		}
		o = Obs(e, step.State, needFeat)
	}
	return st, steps
}

// Converged finds the first test after which all tests stay close to
// the last test. Close means:
//   - the win rate is the same (or within 2 standard errors), and
//   - the reward is within 1% (or within 2 standard errors).
//
// If fullSuccess is true, the last test must win 100% of games.
// It gives -1 if the agent did not converge.
func Converged(evals []EvalStat, fullSuccess bool) int {
	if len(evals) == 0 {
		return -1
	}
	final := evals[len(evals)-1]
	if final.Success == 0 || (fullSuccess && final.Success < 1) {
		return -1
	}
	tolR := max(0.01*math.Abs(final.Reward), 2*final.RewardSE, 1e-9)
	tolS := 2*final.SuccessSE + 1e-9
	conv := -1
	for i := len(evals) - 1; i >= 0; i-- {
		e := evals[i]
		if e.Success >= final.Success-tolS && math.Abs(e.Reward-final.Reward) <= tolR {
			conv = e.Episode
		} else {
			break
		}
	}
	return conv
}

func meanSE(x []float64) (mean, se float64) {
	if len(x) == 0 {
		return 0, 0
	}
	for _, v := range x {
		mean += v
	}
	mean /= float64(len(x))
	if len(x) < 2 {
		return mean, 0
	}
	ss := 0.0
	for _, v := range x {
		ss += (v - mean) * (v - mean)
	}
	return mean, math.Sqrt(ss/float64(len(x)-1)) / math.Sqrt(float64(len(x)))
}

func b2f(b bool) float64 {
	if b {
		return 1
	}
	return 0
}
