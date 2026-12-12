package plan

import (
	"testing"

	"github.com/ezzeldins/SudokuRL/internal/board"
	"github.com/ezzeldins/SudokuRL/internal/env"
)

// With reward -1 for every move and 0 at the goal, the best value is
// minus the number of moves (gamma = 1). So value iteration must agree with BFS.
func TestVIMatchesBFS(t *testing.T) {
	for _, name := range board.PresetNames {
		b, _ := board.Preset(name)
		r := env.RewardsByName("step", 1)
		e := env.NewSingle(b, env.Config{Mode: env.Choose, Rewards: r}, 1)
		vi := ValueIteration(e, 1)
		dist := b.Distances()
		if got := -vi.V[1]; int(got+0.5) != dist[1] {
			t.Fatalf("%s: VI says %v moves, BFS says %d", name, got, dist[1])
		}
		ch := EvalPolicy(e, vi.Policy, 1000)
		if int(ch.ExpLen+0.5) != dist[1] || ch.WinProb < 0.999 {
			t.Fatalf("%s: policy length %v, win %v", name, ch.ExpLen, ch.WinProb)
		}
	}
}

func TestChainPureChance(t *testing.T) {
	// Board with no jumps, N=7: one roll of 6 wins, other rolls may overshoot.
	b := board.New("p", 7, nil)
	e := env.NewSingle(b, env.Config{Mode: env.Random, Rewards: env.SpecRewards()}, 1)
	pol := make([]int, e.NumStates())
	ch := EvalPolicy(e, pol, 2000)
	if ch.WinProb < 0.999 || ch.ExpLen < 2 {
		t.Fatalf("pure chance: win %v len %v", ch.WinProb, ch.ExpLen)
	}
}
