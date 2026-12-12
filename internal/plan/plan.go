// Package plan has methods that use the exact game rules (a model).
// They are not RL. We use them to check the RL agents.
package plan

import (
	"math"

	"github.com/ezzeldins/SudokuRL/internal/env"
)

// VIResult is the result of value iteration.
type VIResult struct {
	V      []float64   // best value of each state
	Q      [][]float64 // best value of each state and action
	Policy []int       // best action in each state
	Iters  int
}

// ValueIteration finds the best policy for a model.
// It repeats V(s) = max_a sum p * (r + gamma * V(s')) until V stops changing.
// The "best" policy gets the most total reward (with discount gamma).
func ValueIteration(m env.Model, gamma float64) VIResult {
	ns, na := m.NumStates(), m.NumActions()
	V := make([]float64, ns)
	Q := make([][]float64, ns)
	for s := range Q {
		Q[s] = make([]float64, na)
	}
	// Save the outcomes once, it is faster.
	outs := make([][][]env.Outcome, ns)
	for s := 0; s < ns; s++ {
		if m.Terminal(s) {
			continue
		}
		outs[s] = make([][]env.Outcome, na)
		for a := 0; a < na; a++ {
			outs[s][a] = m.Outcomes(s, a)
		}
	}
	it := 0
	for ; it < 100000; it++ {
		delta := 0.0
		for s := 0; s < ns; s++ {
			if outs[s] == nil {
				continue
			}
			best := math.Inf(-1)
			for a := 0; a < na; a++ {
				q := 0.0
				for _, o := range outs[s][a] {
					next := 0.0
					if !o.Done {
						next = V[o.S]
					}
					q += o.P * (o.R + gamma*next)
				}
				Q[s][a] = q
				best = max(best, q)
			}
			delta = max(delta, math.Abs(best-V[s]))
			V[s] = best
		}
		if delta < 1e-10 {
			break
		}
	}
	pol := make([]int, ns)
	for s := range pol {
		pol[s] = Argmax(Q[s])
	}
	return VIResult{V: V, Q: Q, Policy: pol, Iters: it}
}

// Argmax gives the index of the biggest value (the first one on ties).
func Argmax(x []float64) int {
	best := 0
	for i := range x {
		if x[i] > x[best]+1e-12 {
			best = i
		}
	}
	return best
}

// ChainResult says how a fixed policy plays, from exact math.
type ChainResult struct {
	WinByT       []float64 // WinByT[t] = chance to be at the goal after t steps
	WinProb      float64   // chance to reach the goal within the step limit
	ExpLen       float64   // expected number of steps, with no step limit
	ExpReturn    float64   // expected total reward (no discount) within the step limit
	ExpLenCapped float64   // expected number of steps with the step limit
}

// EvalPolicy works out how a policy plays, with exact math.
// policy[s] is the action in state s. maxSteps is the step limit.
func EvalPolicy(m env.Model, policy []int, maxSteps int) ChainResult {
	ns := m.NumStates()
	outs := make([][]env.Outcome, ns)
	for s := 0; s < ns; s++ {
		if !m.Terminal(s) {
			outs[s] = m.Outcomes(s, policy[s])
		}
	}
	inf := neverEnds(outs)
	// Expected length with no limit: solve L(s) = 1 + sum p L(s').
	L := make([]float64, ns)
	for s := range L {
		if inf[s] {
			L[s] = math.Inf(1)
		}
	}
	for it := 0; it < 200000; it++ {
		delta := 0.0
		for s := 0; s < ns; s++ {
			if outs[s] == nil || inf[s] {
				continue
			}
			v := 1.0
			for _, o := range outs[s] {
				if !o.Done {
					v += o.P * L[o.S]
				}
			}
			delta = max(delta, math.Abs(v-L[s]))
			L[s] = v
		}
		if delta < 1e-9 {
			break
		}
	}
	res := ChainResult{}
	for _, o := range m.Start() {
		res.ExpLen += o.P * L[o.S]
	}

	// Walk the chances forward step by step.
	dist := make([]float64, ns)
	for _, o := range m.Start() {
		dist[o.S] += o.P
	}
	res.WinByT = make([]float64, maxSteps+1)
	won := 0.0
	for t := 1; t <= maxSteps; t++ {
		next := make([]float64, ns)
		for s, p := range dist {
			if p == 0 {
				continue
			}
			res.ExpLenCapped += p
			for _, o := range outs[s] {
				res.ExpReturn += p * o.P * o.R
				if o.Done {
					won += p * o.P
				} else {
					next[o.S] += p * o.P
				}
			}
		}
		dist = next
		res.WinByT[t] = won
	}
	res.WinProb = won
	return res
}

// neverEnds marks states where the game may never end.
// First we find states that can not reach the end at all ("bad").
// Then every state that can reach a bad state is also marked.
func neverEnds(outs [][]env.Outcome) []bool {
	ns := len(outs)
	rev := make([][]int, ns)
	good := make([]bool, ns)
	var queue []int
	for s, os := range outs {
		if os == nil {
			continue
		}
		for _, o := range os {
			if o.Done {
				if !good[s] {
					good[s] = true
					queue = append(queue, s)
				}
			} else if o.P > 0 {
				rev[o.S] = append(rev[o.S], s)
			}
		}
	}
	for len(queue) > 0 {
		e := queue[0]
		queue = queue[1:]
		for _, s := range rev[e] {
			if !good[s] {
				good[s] = true
				queue = append(queue, s)
			}
		}
	}
	inf := make([]bool, ns)
	queue = queue[:0]
	for s := range outs {
		if outs[s] != nil && !good[s] {
			inf[s] = true
			queue = append(queue, s)
		}
	}
	for len(queue) > 0 {
		e := queue[0]
		queue = queue[1:]
		for _, s := range rev[e] {
			if !inf[s] {
				inf[s] = true
				queue = append(queue, s)
			}
		}
	}
	return inf
}
