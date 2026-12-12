package rl

import "fmt"

// ---------- Q-Learning ----------

// QLearning learns the value of the best action (off-policy).
// Update: Q(s,a) += alpha * (r + gamma * max_a' Q(s',a') - Q(s,a))
type QLearning struct{ table }

func NewQLearning(ns, na int, p Params) *QLearning { return &QLearning{newTable(ns, na, p)} }

func (l *QLearning) Name() string    { return "Q-Learning" }
func (l *QLearning) Start(o Obs) int { return l.act(o.S) }

func (l *QLearning) Observe(o Obs, a int, r float64, o2 Obs, done bool) int {
	target := r
	if !done {
		target += l.p.Gamma * maxOf(l.Q[o2.S])
	}
	l.Q[o.S][a] += l.p.Alpha * (target - l.Q[o.S][a])
	if done {
		return 0
	}
	return l.act(o2.S)
}

func (l *QLearning) End(bool, Obs) {}

// ---------- SARSA ----------

// SARSA learns the value of the policy it follows (on-policy).
// Update: Q(s,a) += alpha * (r + gamma * Q(s',a') - Q(s,a)),
// where a' is the next action it really takes (it may be random).
type SARSA struct{ table }

func NewSARSA(ns, na int, p Params) *SARSA { return &SARSA{newTable(ns, na, p)} }

func (l *SARSA) Name() string    { return "SARSA" }
func (l *SARSA) Start(o Obs) int { return l.act(o.S) }

func (l *SARSA) Observe(o Obs, a int, r float64, o2 Obs, done bool) int {
	if done {
		l.Q[o.S][a] += l.p.Alpha * (r - l.Q[o.S][a])
		return 0
	}
	a2 := l.act(o2.S)
	target := r + l.p.Gamma*l.Q[o2.S][a2]
	l.Q[o.S][a] += l.p.Alpha * (target - l.Q[o.S][a])
	return a2
}

func (l *SARSA) End(bool, Obs) {}

// ---------- Expected SARSA ----------

// ExpectedSARSA is like SARSA, but it uses the mean value of the next
// state under the epsilon-greedy policy. This has less noise.
type ExpectedSARSA struct{ table }

func NewExpectedSARSA(ns, na int, p Params) *ExpectedSARSA {
	return &ExpectedSARSA{newTable(ns, na, p)}
}

func (l *ExpectedSARSA) Name() string    { return "Expected SARSA" }
func (l *ExpectedSARSA) Start(o Obs) int { return l.act(o.S) }

func (l *ExpectedSARSA) Observe(o Obs, a int, r float64, o2 Obs, done bool) int {
	target := r
	if !done {
		target += l.p.Gamma * expected(l.Q[o2.S], l.eps)
	}
	l.Q[o.S][a] += l.p.Alpha * (target - l.Q[o.S][a])
	if done {
		return 0
	}
	return l.act(o2.S)
}

func (l *ExpectedSARSA) End(bool, Obs) {}

// ---------- Monte Carlo ----------

// MonteCarlo waits until the game ends. Then it uses the real total
// reward G from each step: Q(s,a) += alpha * (G - Q(s,a)).
// It uses every visit. If the game was cut by the step limit,
// it starts G from max Q of the last state.
type MonteCarlo struct {
	table
	ep []mcStep
}

type mcStep struct {
	s, a int
	r    float64
}

func NewMonteCarlo(ns, na int, p Params) *MonteCarlo {
	return &MonteCarlo{table: newTable(ns, na, p)}
}

func (l *MonteCarlo) Name() string { return "Monte Carlo" }

func (l *MonteCarlo) Start(o Obs) int {
	l.ep = l.ep[:0]
	return l.act(o.S)
}

func (l *MonteCarlo) Observe(o Obs, a int, r float64, o2 Obs, done bool) int {
	l.ep = append(l.ep, mcStep{o.S, a, r})
	if done {
		return 0
	}
	return l.act(o2.S)
}

func (l *MonteCarlo) End(truncated bool, last Obs) {
	g := 0.0
	if truncated {
		g = maxOf(l.Q[last.S])
	}
	for i := len(l.ep) - 1; i >= 0; i-- {
		st := l.ep[i]
		g = st.r + l.p.Gamma*g
		l.Q[st.s][st.a] += l.p.Alpha * (g - l.Q[st.s][st.a])
	}
	l.ep = l.ep[:0]
}

// ---------- Double Q-Learning ----------

// DoubleQ has two tables, A and B. One table picks the best next action
// and the other table gives its value. This stops Q values from
// growing too big (over-estimation) when results are random.
type DoubleQ struct {
	table // Q = A + B, used to act
	A, B  [][]float64
}

func NewDoubleQ(ns, na int, p Params) *DoubleQ {
	d := &DoubleQ{table: newTable(ns, na, p)}
	d.A, d.B = newTable(ns, na, p).Q, newTable(ns, na, p).Q
	return d
}

func (l *DoubleQ) Name() string    { return "Double Q" }
func (l *DoubleQ) Start(o Obs) int { return l.act(o.S) }

func (l *DoubleQ) Observe(o Obs, a int, r float64, o2 Obs, done bool) int {
	x, y := l.A, l.B
	if l.rng.IntN(2) == 1 {
		x, y = l.B, l.A
	}
	target := r
	if !done {
		best := argmaxRand(x[o2.S], l.rng)
		target += l.p.Gamma * y[o2.S][best]
	}
	x[o.S][a] += l.p.Alpha * (target - x[o.S][a])
	l.Q[o.S][a] = (l.A[o.S][a] + l.B[o.S][a]) / 2
	if done {
		return 0
	}
	return l.act(o2.S)
}

func (l *DoubleQ) End(bool, Obs) {}

// ---------- Random ----------

// RandomAgent picks a random action every time. It never learns.
type RandomAgent struct{ table }

func NewRandom(ns, na int, p Params) *RandomAgent {
	p.Epsilon = 1
	return &RandomAgent{newTable(ns, na, p)}
}

func (l *RandomAgent) Name() string                                          { return "Random" }
func (l *RandomAgent) Start(Obs) int                                         { return l.rng.IntN(len(l.Q[0])) }
func (l *RandomAgent) Observe(_ Obs, _ int, _ float64, _ Obs, done bool) int { return l.Start(Obs{}) }
func (l *RandomAgent) End(bool, Obs)                                         {}
func (l *RandomAgent) Greedy(Obs) int                                        { return l.Start(Obs{}) }
func (l *RandomAgent) SetEpsilon(float64)                                    {}

// ---------- Factory ----------

// TabularNames lists the table algorithms.
var TabularNames = []string{"qlearning", "sarsa", "expsarsa", "mc", "doubleq"}

// NewTabular makes a table agent by name.
func NewTabular(name string, ns, na int, p Params) (Learner, error) {
	switch name {
	case "qlearning", "q", "Q-Learning":
		return NewQLearning(ns, na, p), nil
	case "sarsa", "SARSA":
		return NewSARSA(ns, na, p), nil
	case "expsarsa", "Expected SARSA":
		return NewExpectedSARSA(ns, na, p), nil
	case "mc", "Monte Carlo":
		return NewMonteCarlo(ns, na, p), nil
	case "doubleq", "Double Q":
		return NewDoubleQ(ns, na, p), nil
	case "random", "Random":
		return NewRandom(ns, na, p), nil
	}
	return nil, fmt.Errorf("unknown algorithm %q", name)
}

// PrettyName gives the display name of an algorithm.
func PrettyName(name string) string {
	switch name {
	case "qlearning":
		return "Q-Learning"
	case "sarsa":
		return "SARSA"
	case "expsarsa":
		return "Expected SARSA"
	case "mc":
		return "Monte Carlo"
	case "doubleq":
		return "Double Q"
	case "random":
		return "Random"
	case "dqn":
		return "DQN"
	}
	return name
}
