package dqn

import (
	"math/rand/v2"

	"github.com/ezzeldins/SudokuRL/internal/rl"
)

// Config has the DQN settings.
type Config struct {
	Hidden      []int   // hidden layer sizes
	LR          float64 // learning rate
	Gamma       float64 // discount
	Batch       int     // samples per training step
	Buffer      int     // size of the replay memory
	WarmUp      int     // steps before training starts
	TrainEvery  int     // train once every this many steps
	TargetSync  int     // copy the network to the target network every this many steps
	Double      bool    // use the Double DQN target
	RewardScale float64 // rewards are multiplied by this (smaller numbers train better)
	Clip        float64 // gradient clip
	Seed        uint64
}

// DefaultConfig gives good settings for this game.
func DefaultConfig() Config {
	return Config{
		Hidden: []int{64, 64}, LR: 1e-3, Gamma: 0.99, Batch: 64, Buffer: 50000,
		WarmUp: 500, TrainEvery: 4, TargetSync: 500, Double: true,
		RewardScale: 0.01, Clip: 10, Seed: 1,
	}
}

type transition struct {
	s    []float64
	a    int
	r    float64
	s2   []float64
	done bool
}

// DQN is a Deep Q-Network agent. A neural network gives Q(s, a).
// It learns from a replay memory of old steps, and it uses a second
// "target" network that changes slowly, so learning is more stable.
type DQN struct {
	cfg            Config
	online, target *Net
	buf            []transition
	next           int
	steps          int
	eps            float64
	na             int
	rng            *rand.Rand
	grad           []float64
	q2             []float64
	label          string
}

// New makes a DQN agent for inputs of size inDim and na actions.
func New(inDim, na int, cfg Config) *DQN {
	rng := rand.New(rand.NewPCG(cfg.Seed, cfg.Seed*31+7))
	sizes := append([]int{inDim}, cfg.Hidden...)
	sizes = append(sizes, na)
	d := &DQN{cfg: cfg, na: na, rng: rng, eps: 1, label: "DQN"}
	d.online = NewNet(sizes, rng)
	d.target = NewNet(sizes, rng)
	d.target.CopyFrom(d.online)
	d.grad = make([]float64, na)
	d.q2 = make([]float64, na)
	return d
}

// SetLabel changes the name shown in tables and plots.
func (d *DQN) SetLabel(s string) { d.label = s }

func (d *DQN) Name() string         { return d.label }
func (d *DQN) SetEpsilon(e float64) { d.eps = e }
func (d *DQN) Epsilon() float64     { return d.eps }
func (d *DQN) Start(o rl.Obs) int   { return d.act(o.F) }
func (d *DQN) End(bool, rl.Obs)     {}
func (d *DQN) Greedy(o rl.Obs) int  { return argmax(d.online.Forward(o.F)) }
func (d *DQN) Net() *Net            { return d.online }
func (d *DQN) QValues(f []float64) []float64 {
	return append([]float64(nil), d.online.Forward(f)...)
}

func (d *DQN) act(f []float64) int {
	if d.rng.Float64() < d.eps {
		return d.rng.IntN(d.na)
	}
	return argmax(d.online.Forward(f))
}

// Observe saves the step, trains a little, and picks the next action.
func (d *DQN) Observe(o rl.Obs, a int, r float64, o2 rl.Obs, done bool) int {
	t := transition{s: o.F, a: a, r: r * d.cfg.RewardScale, s2: o2.F, done: done}
	if len(d.buf) < d.cfg.Buffer {
		d.buf = append(d.buf, t)
	} else {
		d.buf[d.next] = t
		d.next = (d.next + 1) % d.cfg.Buffer
	}
	d.steps++
	if d.steps >= d.cfg.WarmUp && d.steps%d.cfg.TrainEvery == 0 {
		d.trainBatch()
	}
	if d.steps%d.cfg.TargetSync == 0 {
		d.target.CopyFrom(d.online)
	}
	if done {
		return 0
	}
	return d.act(o2.F)
}

func (d *DQN) trainBatch() {
	for k := 0; k < d.cfg.Batch; k++ {
		t := &d.buf[d.rng.IntN(len(d.buf))]
		y := t.r
		if !t.done {
			var best int
			if d.cfg.Double {
				best = argmax(d.online.Forward(t.s2)) // online net picks
			}
			copy(d.q2, d.target.Forward(t.s2)) // target net gives the value
			if !d.cfg.Double {
				best = argmax(d.q2)
			}
			y += d.cfg.Gamma * d.q2[best]
		}
		q := d.online.Forward(t.s)
		// Huber loss: square for small errors, straight line for big errors.
		e := q[t.a] - y
		if e > 1 {
			e = 1
		} else if e < -1 {
			e = -1
		}
		clear(d.grad)
		d.grad[t.a] = e
		d.online.Backward(d.grad)
	}
	d.online.Adam(d.cfg.LR, d.cfg.Batch, d.cfg.Clip)
}

func argmax(q []float64) int {
	b := 0
	for i := range q {
		if q[i] > q[b] {
			b = i
		}
	}
	return b
}
