// Package env has the game environments.
// An environment takes an action and gives back a new state and a reward.
package env

import (
	"math/rand/v2"

	"github.com/ezzeldins/SudokuRL/internal/board"
)

// Env is a game the agent can play.
// States and actions are small whole numbers, so tables can use them.
type Env interface {
	NumStates() int  // how many states there are
	NumActions() int // how many actions there are
	Reset() int      // start a new game, give the first state
	Step(a int) Step // do action a
	State() int      // the state now
	Board() *board.Board
	Pos() int // where the agent is now
}

// FeatureEnv can also give a list of numbers about the state.
// The DQN uses these numbers.
type FeatureEnv interface {
	Env
	FeatureDim() int
	Features(dst []float64) // writes the numbers for the state now
}

// Step is what happens after one action.
type Step struct {
	State  int
	Reward float64
	Done   bool // true when the game is over
	Won    bool // true when the agent reached the goal (or won the match)
	Info   Info
}

// Event says what kind of square the agent landed on.
type Event int

const (
	Normal Event = iota
	Ladder
	Snake
	Invalid // the move goes past the last square
	Goal
	Pass    // the agent did not move (random dice mode)
	Blocked // the shield stopped a snake
)

func (e Event) String() string {
	return [...]string{"normal", "ladder", "snake", "invalid", "goal", "pass", "blocked"}[e]
}

// Info has extra facts about a step. The TUI shows them.
type Info struct {
	Dice   int // the dice value used (chosen or rolled)
	From   int // square before the move
	Target int // square the dice points to
	To     int // square after snakes and ladders
	Event  Event
	Shield bool // the agent used the shield on this step

	// For the two player game.
	Opp         *Info // the move of the other player, if there was one
	Captured    bool  // the agent sent the other player home
	WasCaptured bool  // the other player sent the agent home
}

// Rewards is the reward table.
type Rewards struct {
	Name    string
	Goal    float64
	Ladder  float64
	Snake   float64
	Normal  float64
	Invalid float64
	Pass    float64
	// Potential shaping: we add Gamma*Phi(s') - Phi(s).
	// Phi(s) = Potential * s / N. Zero means "off".
	Potential float64
	Gamma     float64
}

// SpecRewards is the reward table from the project brief.
func SpecRewards() Rewards {
	return Rewards{Name: "spec", Goal: 100, Ladder: 20, Snake: -20, Normal: -1, Invalid: -10, Pass: -1}
}

// RewardsByName gives a reward table by its name.
// Names: spec, sparse, step, ladder-hack, potential.
func RewardsByName(name string, gamma float64) Rewards {
	r := SpecRewards()
	r.Name = name
	switch name {
	case "sparse":
		r = Rewards{Name: name, Goal: 100}
	case "step":
		r = Rewards{Name: name, Goal: -1, Ladder: -1, Snake: -1, Normal: -1, Invalid: -1, Pass: -1}
	case "ladder-hack":
		r.Ladder = 60
	case "potential":
		r.Potential = 50
		r.Gamma = gamma
	}
	return r
}

// RewardNames lists the reward tables we test.
var RewardNames = []string{"spec", "sparse", "step", "ladder-hack", "potential"}

// reward gives the reward for an event. It does not add shaping.
func (r Rewards) reward(e Event) float64 {
	switch e {
	case Goal:
		return r.Goal
	case Ladder:
		return r.Ladder
	case Snake:
		return r.Snake
	case Invalid:
		return r.Invalid
	case Pass:
		return r.Pass
	}
	return r.Normal // Normal and Blocked
}

// shape adds potential shaping. done means the new state is the end.
func (r Rewards) shape(from, to, n int, done bool) float64 {
	if r.Potential == 0 {
		return 0
	}
	phi := func(s int) float64 { return r.Potential * float64(s) / float64(n) }
	next := phi(to)
	if done {
		next = 0 // the end state has potential 0
	}
	return r.Gamma*next - phi(from)
}

// Move does one move on a board. It does not change anything.
// It gives the new square and what happened.
func Move(b *board.Board, pos, dice int, shield bool) (to int, e Event) {
	target := pos + dice
	if target > b.N {
		return pos, Invalid // the agent stays
	}
	end := b.Dest(target)
	switch {
	case end < target && shield:
		end, e = target, Blocked
	case end < target:
		e = Snake
	case end > target:
		e = Ladder
	default:
		e = Normal
	}
	if end == b.N {
		e = Goal
	}
	return end, e
}

// NewRNG makes a random number maker from a seed.
func NewRNG(seed uint64) *rand.Rand {
	return rand.New(rand.NewPCG(seed, seed^0x9e3779b97f4a7c15))
}
