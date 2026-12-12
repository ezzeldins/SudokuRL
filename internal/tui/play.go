package tui

import (
	"fmt"
	"math/rand/v2"

	"github.com/charmbracelet/lipgloss"

	"github.com/ezzeldins/SudokuRL/internal/board"
	"github.com/ezzeldins/SudokuRL/internal/env"
	"github.com/ezzeldins/SudokuRL/internal/plan"
	"github.com/ezzeldins/SudokuRL/internal/rl"
	"github.com/ezzeldins/SudokuRL/internal/train"
)

// Policies you can watch.
const (
	polRandom  = "random"
	polTrained = "trained"
	polBFS     = "bfs"
	polBest    = "best"
)

var polText = map[string]string{
	polRandom:  "Random agent (before training)",
	polTrained: "Trained agent (greedy, no exploring)",
	polBFS:     "BFS shortest path (not RL)",
	polBest:    "Value iteration (best policy, not RL)",
}

// game is one game you watch on the Play screen.
type game struct {
	e        env.Env
	name     string
	pol      func(rl.Obs) int
	feat     bool
	obs      rl.Obs
	steps    int
	reward   float64
	done     bool
	won      bool
	log      []string
	trail    []int
	dice     int
	maxSteps int
	games    int // games played with this policy
	wins     int
	sumMoves int
}

func newGame(e env.Env, name string, pol func(rl.Obs) int, feat bool) *game {
	g := &game{e: e, name: name, pol: pol, feat: feat, maxSteps: 10 * e.Board().N}
	g.reset()
	return g
}

func (g *game) reset() {
	g.obs = train.Obs(g.e, g.e.Reset(), g.feat)
	g.steps, g.reward, g.done, g.won, g.dice = 0, 0, false, false, 0
	g.trail = []int{g.e.Pos()}
	g.log = nil
	if v, ok := g.e.(*env.Versus); ok && v.FirstMove != nil {
		g.addLog(sOpp.Render("other ") + moveText(*v.FirstMove, v.Board()))
	}
}

func (g *game) addLog(s string) {
	g.log = append(g.log, s)
	if len(g.log) > 200 {
		g.log = g.log[len(g.log)-200:]
	}
}

// step does one move. When the game ends, it starts a new one on the next call.
func (g *game) step() {
	if g.done {
		g.reset()
		return
	}
	a := g.pol(g.obs)
	st := g.e.Step(a)
	g.steps++
	g.reward += st.Reward
	g.dice = st.Info.Dice
	g.trail = append(g.trail, st.Info.To)
	if len(g.trail) > 8 {
		g.trail = g.trail[len(g.trail)-8:]
	}
	line := moveText(st.Info, g.e.Board())
	if s, ok := g.e.(*env.Single); ok && s.Config().Mode == env.Random {
		line = fmt.Sprintf("roll %d %-6s ", st.Info.Dice, s.Actions()[a]) + line
	}
	g.addLog(sAgent.Render("agent ") + line + rewardText(st.Reward))
	if st.Info.Captured {
		g.addLog(sGold.Render("      captured the other player! it goes to 1"))
	}
	if st.Info.Opp != nil {
		g.addLog(sOpp.Render("other ") + moveText(*st.Info.Opp, g.e.Board()))
		if st.Info.WasCaptured {
			g.addLog(sBad.Render("      the other player captured the agent! back to 1"))
		}
	}
	g.obs = train.Obs(g.e, st.State, g.feat)
	if st.Done || g.steps >= g.maxSteps {
		g.done, g.won = true, st.Won
		g.games++
		g.sumMoves += g.steps
		if st.Won {
			g.wins++
			g.addLog(sGold.Render(fmt.Sprintf("★ goal in %d moves, total reward %.0f", g.steps, g.reward)))
		} else if st.Done {
			g.addLog(sBad.Render(fmt.Sprintf("✗ the other player won (%d moves)", g.steps)))
		} else {
			g.addLog(sBad.Render(fmt.Sprintf("✗ step limit (%d moves)", g.steps)))
		}
	}
}

func moveText(in env.Info, b *board.Board) string {
	ev := ""
	switch in.Event {
	case env.Ladder:
		ev = sGood.Render(fmt.Sprintf("ladder ▲ %d", in.To))
	case env.Snake:
		ev = sBad.Render(fmt.Sprintf("snake ▼ %d", in.To))
	case env.Invalid:
		ev = sMuted.Render("too far: stay")
	case env.Goal:
		ev = sGold.Render("GOAL!")
	case env.Pass:
		return sMuted.Render(fmt.Sprintf("%3d pass", in.From)) + "  "
	case env.Blocked:
		ev = sGold.Render("shield stops snake!")
	}
	target := in.Target
	if in.Event == env.Invalid {
		target = in.From
	}
	return fmt.Sprintf("%3d ─%d→ %3d ", in.From, in.Dice, min(target, b.N)) + ev + " "
}

func rewardText(r float64) string {
	st := sMuted
	switch {
	case r > 0:
		st = sGood
	case r < -5:
		st = sBad
	}
	return st.Render(fmt.Sprintf("%+.0f", r))
}

// randomPolicy picks a random action.
func randomPolicy(na int, seed uint64) func(rl.Obs) int {
	rng := rand.New(rand.NewPCG(seed, seed+3))
	return func(rl.Obs) int { return rng.IntN(na) }
}

// bfsPolicyFor gives the BFS policy (only when the agent picks the dice).
func bfsPolicyFor(e env.Env) (func(rl.Obs) int, bool) {
	s, ok := e.(*env.Single)
	if !ok || s.Config().Mode != env.Choose {
		return nil, false
	}
	b := s.Board()
	dist := b.Distances()
	return func(o rl.Obs) int { return max(0, b.BFSAction(o.S, dist)-1) }, true
}

// bestPolicyFor gives the value iteration policy (only for one player games).
func bestPolicyFor(e env.Env, gamma float64) (func(rl.Obs) int, bool) {
	s, ok := e.(*env.Single)
	if !ok {
		return nil, false
	}
	vi := plan.ValueIteration(s, gamma)
	return func(o rl.Obs) int { return vi.Policy[o.S] }, true
}

// sideBySide joins blocks with a gap.
func sideBySide(gap int, blocks ...string) string {
	var parts []string
	for i, b := range blocks {
		if i > 0 {
			parts = append(parts, lipgloss.NewStyle().Width(gap).Render(""))
		}
		parts = append(parts, b)
	}
	return lipgloss.JoinHorizontal(lipgloss.Top, parts...)
}
