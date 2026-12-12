// Package rl has the learning agents.
package rl

import (
	"math"
	"math/rand/v2"
)

// Obs is what the agent sees: a state number, and for the DQN a list of numbers.
type Obs struct {
	S int
	F []float64
}

// Learner is an agent that learns from playing.
//
// The training loop calls:
//
//	a := Start(o)                  at the start of a game
//	a = Observe(o, a, r, o2, done) after each step; it learns and gives the next action
//	End(truncated, last)           at the end of a game
type Learner interface {
	Name() string
	Start(o Obs) int
	Observe(o Obs, a int, r float64, o2 Obs, done bool) int
	End(truncated bool, last Obs)
	Greedy(o Obs) int // best action, no exploring
	SetEpsilon(e float64)
	Epsilon() float64
}

// Tabular is a learner with a Q table.
type Tabular interface {
	Learner
	QTable() [][]float64
}

// Params are the learning settings.
type Params struct {
	Alpha   float64 // learning rate
	Gamma   float64 // discount
	Epsilon float64 // start value of epsilon
	QInit   float64 // start value in the Q table
	Seed    uint64
}

// DefaultParams are the settings we use most of the time.
func DefaultParams() Params {
	return Params{Alpha: 0.1, Gamma: 0.99, Epsilon: 1, QInit: 0, Seed: 1}
}

// table is shared by all table agents.
type table struct {
	p   Params
	Q   [][]float64
	eps float64
	rng *rand.Rand
}

func newTable(ns, na int, p Params) table {
	q := make([][]float64, ns)
	for s := range q {
		q[s] = make([]float64, na)
		for a := range q[s] {
			q[s][a] = p.QInit
		}
	}
	return table{p: p, Q: q, eps: p.Epsilon, rng: rand.New(rand.NewPCG(p.Seed, p.Seed+101))}
}

func (t *table) QTable() [][]float64  { return t.Q }
func (t *table) SetEpsilon(e float64) { t.eps = e }
func (t *table) Epsilon() float64     { return t.eps }

// Greedy gives the best action. Ties are broken at random.
func (t *table) Greedy(o Obs) int { return argmaxRand(t.Q[o.S], t.rng) }

// act is epsilon-greedy: with chance epsilon it picks a random action,
// else it picks the best action.
func (t *table) act(s int) int {
	if t.rng.Float64() < t.eps {
		return t.rng.IntN(len(t.Q[s]))
	}
	return argmaxRand(t.Q[s], t.rng)
}

// EpsGreedy picks an action with epsilon-greedy from a list of values.
func EpsGreedy(q []float64, eps float64, rng *rand.Rand) int {
	if rng.Float64() < eps {
		return rng.IntN(len(q))
	}
	return argmaxRand(q, rng)
}

func argmaxRand(q []float64, rng *rand.Rand) int {
	best, count := 0, 0
	bv := math.Inf(-1)
	for a, v := range q {
		switch {
		case v > bv:
			best, bv, count = a, v, 1
		case v == bv:
			count++
			if rng.IntN(count) == 0 {
				best = a
			}
		}
	}
	return best
}

func maxOf(q []float64) float64 {
	m := q[0]
	for _, v := range q[1:] {
		m = max(m, v)
	}
	return m
}

// expected gives the mean of Q under the epsilon-greedy policy.
func expected(q []float64, eps float64) float64 {
	n := float64(len(q))
	best := maxOf(q)
	sum := 0.0
	for _, v := range q {
		sum += v
	}
	// Each action gets eps/n. The best actions share the rest,
	// and they all have the same value.
	return eps/n*sum + (1-eps)*best
}

// Schedule gives epsilon for an episode.
type Schedule func(ep, total int) float64

// ExpDecay goes from start to end. It reaches end at frac of all episodes.
func ExpDecay(start, end, frac float64) Schedule {
	return func(ep, total int) float64 {
		k := frac * float64(total)
		if k <= 0 {
			return end
		}
		rate := math.Pow(end/start, 1/k)
		return max(end, start*math.Pow(rate, float64(ep)))
	}
}

// Constant keeps epsilon the same.
func Constant(e float64) Schedule {
	return func(int, int) float64 { return e }
}
