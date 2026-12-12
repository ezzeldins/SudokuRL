package tui

import (
	"fmt"
	"math"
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
	sure     func(rl.Obs) bool // true: the policy always picks the same action here. nil: it is random.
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
	stuck    bool        // the game stopped because the agent can never reach the goal
	seen     map[int]int // squares since the last pick that was not sure
	lastLine string      // the last log line, to join lines that repeat
	repeat   int
}

func newGame(e env.Env, name string, pol func(rl.Obs) int, sure func(rl.Obs) bool, feat bool) *game {
	g := &game{e: e, name: name, pol: pol, sure: sure, feat: feat, maxSteps: 10 * e.Board().N}
	g.reset()
	return g
}

func (g *game) reset() {
	g.obs = train.Obs(g.e, g.e.Reset(), g.feat)
	g.steps, g.reward, g.done, g.won, g.dice, g.stuck = 0, 0, false, false, 0, false
	g.trail = []int{g.e.Pos()}
	g.seen = map[int]int{g.e.Pos(): 1}
	g.log, g.lastLine, g.repeat = nil, "", 0
	if v, ok := g.e.(*env.Versus); ok && v.FirstMove != nil {
		g.addLog(sOpp.Render("other ") + moveText(*v.FirstMove, v.Board()))
	}
}

// addLog adds a line. When the same line comes again, it shows "×2", "×3" and so on.
func (g *game) addLog(s string) {
	if s == g.lastLine && len(g.log) > 0 {
		g.repeat++
		g.log[len(g.log)-1] = s + sMuted.Render(fmt.Sprintf(" ×%d", g.repeat))
		return
	}
	g.lastLine, g.repeat = s, 1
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
	sure := g.sure != nil && g.sure(g.obs)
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
	var why []string
	if !st.Done {
		why = g.checkStuck(st.Info, sure)
	}
	if st.Done || g.steps >= g.maxSteps || why != nil {
		g.done, g.won, g.stuck = true, st.Won, why != nil
		g.games++
		g.sumMoves += g.steps
		if g.stuck {
			g.addLog(sBad.Render(why[0]))
			for _, l := range why[1:] {
				g.addLog(sMuted.Render("  " + l))
			}
		} else if st.Won {
			g.wins++
			g.addLog(sGold.Render(fmt.Sprintf("★ goal in %d moves, total reward %.0f", g.steps, g.reward)))
		} else if st.Done {
			g.addLog(sBad.Render(fmt.Sprintf("✗ the other player won (%d moves)", g.steps)))
		} else {
			g.addLog(sBad.Render(fmt.Sprintf("✗ step limit (%d moves)", g.steps)))
		}
	}
}

// checkStuck says why the agent can never reach the goal from here, or nil.
// It only looks at policies that always pick the same action in a state,
// because a random pick can always get out.
func (g *game) checkStuck(in env.Info, sure bool) []string {
	if g.sure == nil {
		return nil
	}
	switch x := g.e.(type) {
	case *env.Dynamic:
		return g.checkLoop(in, sure)
	case *env.Single:
		if x.Config().Mode == env.Choose {
			return g.checkLoop(in, sure)
		}
		if x.Config().AllowPass && in.Event == env.Pass && !g.feat {
			return g.checkPass(x)
		}
	}
	return nil
}

// checkLoop is for games with no luck: the agent picks the dice, and the
// board does not change in a game. Then the same square always gives the
// same pick. So if the agent comes back to a square, and every pick on the
// way was sure, it goes round the same loop for ever.
// We stop on the third visit, so you can see the loop two times.
func (g *game) checkLoop(in env.Info, sure bool) []string {
	pos := g.e.Pos()
	if !sure {
		clear(g.seen)
	}
	g.seen[pos]++
	if g.seen[pos] < 3 {
		return nil
	}
	if in.Event == env.Invalid {
		return append([]string{
			fmt.Sprintf("✗ stuck at square %d", in.From),
			fmt.Sprintf("it picks dice %d every time.", in.Dice),
			fmt.Sprintf("%d + %d = %d is past %d,", in.From, in.Dice, in.From+in.Dice, g.e.Board().N),
			fmt.Sprintf("so it stays on %d.", in.From),
		}, g.advice(false)...)
	}
	return append([]string{
		"✗ stuck in a loop",
		fmt.Sprintf("it comes back to square %d", pos),
		"again and again.",
	}, g.advice(true)...)
}

// checkPass is for random dice with pass. If the agent passes on all
// 6 rolls on this square, it will never move again.
func (g *game) checkPass(x *env.Single) []string {
	pos, sh := x.Pos(), x.ShieldLeft()
	for roll := 1; roll <= 6; roll++ {
		o := rl.Obs{S: x.Encode(pos, roll, sh)}
		if !g.sure(o) || x.Actions()[g.pol(o)] != env.ActPass {
			return nil
		}
	}
	return append([]string{
		fmt.Sprintf("✗ stuck at square %d", pos),
		"it passes on every roll,",
		"so it never moves again.",
	}, g.advice(false)...)
}

// advice says what to do about a stuck agent.
// The lines are short, so they fit in the smallest side panel.
func (g *game) advice(loop bool) []string {
	switch {
	case g.name == polTrained && loop:
		return []string{"Maybe it needs more training.", "Or the loop pays more reward", "than the goal."}
	case g.name == polTrained:
		return []string{"It needs more training."}
	case loop:
		return []string{"On this board, the loop pays", "more reward than the goal."}
	}
	return nil
}

// surePolicy says if a trained agent always picks the same action in a state.
// A table agent is not sure when two actions have the same best value,
// because then it picks one of them at random. The DQN is always sure.
func surePolicy(l rl.Learner) func(rl.Obs) bool {
	t, ok := l.(rl.Tabular)
	if !ok {
		return func(rl.Obs) bool { return true }
	}
	return func(o rl.Obs) bool {
		q := t.QTable()[o.S]
		best, n := math.Inf(-1), 0
		for _, v := range q {
			switch {
			case v > best:
				best, n = v, 1
			case v == best:
				n++
			}
		}
		return n == 1
	}
}

// always is for policies with no luck at all (BFS and value iteration).
func always(rl.Obs) bool { return true }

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
