package tui

import (
	"strings"
	"testing"

	"github.com/ezzeldins/SudokuRL/internal/board"
	"github.com/ezzeldins/SudokuRL/internal/env"
	"github.com/ezzeldins/SudokuRL/internal/rl"
)

func never(rl.Obs) bool { return false }

// play runs a game until it ends and gives the log as one text.
func play(g *game) string {
	for i := 0; i < 10000 && !g.done; i++ {
		g.step()
	}
	return strings.Join(g.log, "\n")
}

func chooseGame(b *board.Board, pol func(rl.Obs) int, sure func(rl.Obs) bool) *game {
	e := env.NewSingle(b, env.Config{Mode: env.Choose, Rewards: env.SpecRewards()}, 1)
	return newGame(e, polTrained, pol, sure, false)
}

// A sure agent that picks a move past the goal stays on the same square
// for ever. The game must stop early and say why.
func TestStuckTooFar(t *testing.T) {
	b := board.New("T", 20, nil)
	g := chooseGame(b, func(rl.Obs) int { return 5 }, always) // always dice 6
	log := play(g)
	// 1 → 7 → 13 → 19, then 19 + 6 = 25 is past 20.
	if !g.stuck || g.won {
		t.Fatalf("want stuck, got stuck=%v won=%v\n%s", g.stuck, g.won, log)
	}
	if g.steps != 5 {
		t.Errorf("want 5 moves (3 moves + 2 too far), got %d", g.steps)
	}
	if !strings.Contains(log, "stuck at square 19") {
		t.Errorf("missing reason:\n%s", log)
	}
	if !strings.Contains(log, "×2") {
		t.Errorf("the two same lines should be joined as ×2:\n%s", log)
	}
}

// When the agent is not sure (a tie, picked at random), the same pick
// may not come again, so we must not stop the game.
func TestNotSureIsNotStuck(t *testing.T) {
	b := board.New("T", 20, nil)
	g := chooseGame(b, func(rl.Obs) int { return 5 }, never)
	play(g)
	if g.stuck {
		t.Fatal("a pick that is not sure must not count as stuck")
	}
	if g.steps != g.maxSteps {
		t.Errorf("want the step limit %d, got %d", g.maxSteps, g.steps)
	}
}

// Ladder 3 → 10 and snake 12 → 2 make a loop. A sure agent that takes
// them again and again must be stopped.
func TestStuckLoop(t *testing.T) {
	b := board.New("T", 20, map[int]int{3: 10, 12: 2})
	pick := map[int]int{1: 2, 2: 1, 10: 2} // dice values
	g := chooseGame(b, func(o rl.Obs) int { return pick[o.S] - 1 }, always)
	log := play(g)
	if !g.stuck {
		t.Fatalf("want stuck in a loop:\n%s", log)
	}
	if !strings.Contains(log, "stuck in a loop") {
		t.Errorf("missing reason:\n%s", log)
	}
}

// A good sure policy (BFS) must reach the goal, not be stopped.
func TestBFSNotStuck(t *testing.T) {
	for _, name := range []string{"B30", "B50", "B100"} {
		b, _ := board.Preset(name)
		e := env.NewSingle(b, env.Config{Mode: env.Choose, Rewards: env.SpecRewards()}, 1)
		pol, _ := bfsPolicyFor(e)
		g := newGame(e, polBFS, pol, always, false)
		play(g)
		if !g.won || g.stuck {
			t.Errorf("%s: BFS should win, got won=%v stuck=%v", name, g.won, g.stuck)
		}
	}
}

// With random dice and pass, an agent that passes on all 6 rolls never moves.
func TestStuckPass(t *testing.T) {
	b, _ := board.Preset("B30")
	e := env.NewSingle(b, env.Config{Mode: env.Random, AllowPass: true, Rewards: env.SpecRewards()}, 1)
	passIdx := -1
	for i, k := range e.Actions() {
		if k == env.ActPass {
			passIdx = i
		}
	}
	g := newGame(e, polTrained, func(rl.Obs) int { return passIdx }, always, false)
	log := play(g)
	if !g.stuck || g.steps != 1 {
		t.Fatalf("want stuck after 1 pass, got stuck=%v steps=%d\n%s", g.stuck, g.steps, log)
	}
	if !strings.Contains(log, "it passes on every roll") {
		t.Errorf("missing reason:\n%s", log)
	}
}

// surePolicy: a tie is not sure, one best value is sure.
func TestSurePolicy(t *testing.T) {
	l, _ := rl.NewTabular("qlearning", 3, 3, rl.Params{Alpha: 0.1, Gamma: 0.9, Seed: 1})
	q := l.(rl.Tabular).QTable()
	q[1] = []float64{1, 5, 2}
	q[2] = []float64{5, 1, 5}
	sure := surePolicy(l)
	if sure(rl.Obs{S: 0}) {
		t.Error("all zero is a tie, so not sure")
	}
	if !sure(rl.Obs{S: 1}) {
		t.Error("one best value should be sure")
	}
	if sure(rl.Obs{S: 2}) {
		t.Error("two best values should not be sure")
	}
}
