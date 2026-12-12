package env

import (
	"math/rand/v2"

	"github.com/ezzeldins/SudokuRL/internal/board"
)

// OppKind is the kind of the other player.
type OppKind int

const (
	OppRandom OppKind = iota // picks a random dice value
	OppGreedy                // picks the move that goes the furthest now
	OppRacer                 // follows the BFS shortest path
)

func (o OppKind) String() string {
	return [...]string{"random", "greedy", "racer"}[o]
}

// OppKinds lists all opponents.
var OppKinds = []OppKind{OppRandom, OppGreedy, OppRacer}

// Versus is a game for two players. Both players pick their dice value.
// They take turns. The first player to reach the goal wins.
// Capture rule: if you land on the square of the other player,
// the other player goes back to square 1.
// The state is (my square, other square).
type Versus struct {
	b       *board.Board
	rng     *rand.Rand
	opp     OppKind
	rewards Rewards
	Lose    float64 // reward when the other player wins
	dist    []int

	me, op int
	// OppFirst is true when the other player moved first in this game.
	OppFirst bool
	// FirstMove is the move the other player made in Reset (if any).
	FirstMove *Info
}

// NewVersus makes a two player game.
func NewVersus(b *board.Board, opp OppKind, r Rewards, seed uint64) *Versus {
	v := &Versus{b: b, rng: NewRNG(seed), opp: opp, rewards: r, Lose: -r.Goal, dist: b.Distances()}
	if v.Lose == 0 {
		v.Lose = -100
	}
	v.Reset()
	return v
}

func (v *Versus) Board() *board.Board { return v.b }
func (v *Versus) Pos() int            { return v.me }

// OppPos gives the square of the other player.
func (v *Versus) OppPos() int     { return v.op }
func (v *Versus) Opp() OppKind    { return v.opp }
func (v *Versus) NumActions() int { return 6 }
func (v *Versus) NumStates() int  { return (v.b.N + 1) * (v.b.N + 1) }
func (v *Versus) State() int      { return v.me*(v.b.N+1) + v.op }

// Decode gives (my square, other square) for a state.
func (v *Versus) Decode(s int) (me, op int) { return s / (v.b.N + 1), s % (v.b.N + 1) }

// Reset starts a new game. Who goes first is random.
func (v *Versus) Reset() int {
	v.me, v.op = 1, 1
	v.OppFirst = v.rng.IntN(2) == 1
	v.FirstMove = nil
	if v.OppFirst {
		info := v.oppMove()
		v.FirstMove = &info
	}
	return v.State()
}

// Step: the agent moves with dice a+1, then the other player moves.
func (v *Versus) Step(a int) Step {
	to, ev := Move(v.b, v.me, a+1, false)
	info := Info{Dice: a + 1, From: v.me, Target: v.me + a + 1, To: to, Event: ev}
	r := v.rewards.reward(ev)
	v.me = to
	if ev == Goal {
		return Step{State: v.State(), Reward: r, Done: true, Won: true, Info: info}
	}
	if v.me == v.op && v.me != 1 {
		v.op = 1
		info.Captured = true
	}
	opp := v.oppMove()
	info.Opp = &opp
	if opp.Event == Goal {
		return Step{State: v.State(), Reward: r + v.Lose, Done: true, Won: false, Info: info}
	}
	if opp.Captured {
		info.WasCaptured = true
	}
	return Step{State: v.State(), Reward: r, Info: info}
}

// oppMove makes the other player move. It may send the agent home.
func (v *Versus) oppMove() Info {
	d := v.oppDice()
	to, ev := Move(v.b, v.op, d, false)
	info := Info{Dice: d, From: v.op, Target: v.op + d, To: to, Event: ev}
	v.op = to
	if ev != Goal && v.op == v.me && v.op != 1 {
		v.me = 1
		info.Captured = true
	}
	return info
}

func (v *Versus) oppDice() int {
	switch v.opp {
	case OppGreedy:
		return v.pickBest(func(to int) float64 {
			score := float64(to)
			if to == v.me && to != 1 {
				score += 0.5 // likes to capture
			}
			return score
		})
	case OppRacer:
		return v.pickBest(func(to int) float64 {
			if v.dist[to] < 0 {
				return -1e9
			}
			return -float64(v.dist[to])
		})
	}
	return 1 + v.rng.IntN(6)
}

// pickBest picks the dice value with the best score. Ties are random.
func (v *Versus) pickBest(score func(to int) float64) int {
	best, bestScore, count := 1, -1e18, 0
	for d := 1; d <= 6; d++ {
		to, _ := Move(v.b, v.op, d, false)
		s := score(to)
		switch {
		case s > bestScore:
			best, bestScore, count = d, s, 1
		case s == bestScore:
			count++
			if v.rng.IntN(count) == 0 {
				best = d
			}
		}
	}
	return best
}
