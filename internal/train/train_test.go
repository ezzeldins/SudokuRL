package train

import (
	"math"
	"math/rand/v2"
	"testing"

	"github.com/ezzeldins/SudokuRL/internal/board"
	"github.com/ezzeldins/SudokuRL/internal/env"
	"github.com/ezzeldins/SudokuRL/internal/rl"
	"github.com/ezzeldins/SudokuRL/internal/rl/dqn"
)

func TestQLearningFindsShortPath(t *testing.T) {
	b, _ := board.Preset("B30")
	mk := func(seed uint64) env.Env {
		return env.NewSingle(b, env.Config{Mode: env.Choose, Rewards: env.RewardsByName("step", 0.99)}, seed)
	}
	e := mk(1)
	for _, name := range rl.TabularNames {
		p := rl.DefaultParams()
		l, _ := rl.NewTabular(name, e.NumStates(), e.NumActions(), p)
		res := Run(mk(1), l, Config{
			Episodes: 3000, MaxSteps: 300, Eps: rl.ExpDecay(1, 0.01, 0.7),
			EvalEvery: 100, EvalRuns: 1, MakeEval: mk, FullSuccess: true,
		})
		if res.Final.Success < 1 {
			t.Fatalf("%s: did not reach the goal", name)
		}
		if int(res.Final.Moves) != b.Distances()[1] {
			t.Errorf("%s: %v moves, BFS has %d", name, res.Final.Moves, b.Distances()[1])
		}
	}
}

func TestConverged(t *testing.T) {
	ev := []EvalStat{
		{Episode: 10, Success: 0, Reward: -50},
		{Episode: 20, Success: 1, Reward: 90},
		{Episode: 30, Success: 1, Reward: 95},
		{Episode: 40, Success: 1, Reward: 95},
	}
	if c := Converged(ev, true); c != 30 {
		t.Fatalf("got %d want 30", c)
	}
}

// Check the network gradient against a slow number estimate.
func TestNetGradient(t *testing.T) {
	rng := rand.New(rand.NewPCG(1, 2))
	n := dqn.NewNet([]int{5, 7, 3}, rng)
	x := []float64{0.3, -0.2, 0.9, 0.1, 0.5}
	// loss = 0.5 * (out[1] - 2)^2
	loss := func() float64 {
		o := n.Forward(x)
		return 0.5 * (o[1] - 2) * (o[1] - 2)
	}
	n.ZeroGrad()
	o := n.Forward(x)
	g := []float64{0, o[1] - 2, 0}
	n.Backward(g)
	// Read the gradient with Adam turned off: use the stored values.
	w := n.W[0]
	for _, i := range []int{0, 3, 11, 20} {
		old := w[i]
		w[i] = old + 1e-6
		lp := loss()
		w[i] = old - 1e-6
		lm := loss()
		w[i] = old
		num := (lp - lm) / 2e-6
		got := dqn.GradW(n, 0, i)
		if math.Abs(num-got) > 1e-5 {
			t.Fatalf("weight %d: number %v, backprop %v", i, num, got)
		}
	}
}
