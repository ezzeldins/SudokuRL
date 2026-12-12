package env

import (
	"github.com/ezzeldins/SudokuRL/internal/board"
)

// ObsKind says what the agent can see on a changing board.
type ObsKind int

const (
	ObsPos   ObsKind = iota // only the square number
	ObsLocal                // the kind of each of the next 6 squares
)

func (o ObsKind) String() string {
	if o == ObsLocal {
		return "local"
	}
	return "pos"
}

// Local square kinds.
const (
	kInvalid = iota
	kSnake
	kNormal
	kLadder
	kGoal
	numKinds
)

// Dynamic is a one player game (agent picks the dice) where the board
// changes. NextBoard gives the board for each new game.
type Dynamic struct {
	Obs       ObsKind
	Rewards   Rewards
	NextBoard func(episode int) *board.Board

	b       *board.Board
	pos     int
	episode int
}

// NewDynamic makes a game with a changing board.
func NewDynamic(n int, obs ObsKind, r Rewards, next func(episode int) *board.Board) *Dynamic {
	d := &Dynamic{Obs: obs, Rewards: r, NextBoard: next}
	d.b = next(0)
	if d.b.N != n {
		panic("env: board size does not match")
	}
	d.pos = 1
	return d
}

// NewBoardStream gives a function that makes a new random board
// every k games. The boards come from the seed, so they repeat.
func NewBoardStream(opt board.Options, seed uint64, every int) func(int) *board.Board {
	var last *board.Board
	lastID := -1
	return func(ep int) *board.Board {
		id := ep / max(1, every)
		if id != lastID || last == nil {
			last = board.Generate("dyn", opt, seed+uint64(id)*104729)
			lastID = id
		}
		return last
	}
}

// NewBoardList gives a function that walks through a list of boards.
func NewBoardList(list []*board.Board) func(int) *board.Board {
	return func(ep int) *board.Board { return list[ep%len(list)] }
}

func (d *Dynamic) Board() *board.Board { return d.b }
func (d *Dynamic) Pos() int            { return d.pos }
func (d *Dynamic) NumActions() int     { return 6 }

// NumStates gives the number of states the table needs.
func (d *Dynamic) NumStates() int {
	if d.Obs == ObsLocal {
		n := 1
		for i := 0; i < 6; i++ {
			n *= numKinds
		}
		return n
	}
	return d.b.N + 1
}

// Reset starts a new game. It may use a new board.
func (d *Dynamic) Reset() int {
	d.b = d.NextBoard(d.episode)
	d.episode++
	d.pos = 1
	return d.State()
}

// State gives the state number now.
func (d *Dynamic) State() int {
	if d.Obs == ObsPos {
		return d.pos
	}
	return LocalCode(d.b, d.pos)
}

// LocalCode gives one number for the kinds of the next 6 squares.
func LocalCode(b *board.Board, pos int) int {
	code := 0
	for dice := 6; dice >= 1; dice-- {
		_, ev := Move(b, pos, dice, false)
		k := kNormal
		switch ev {
		case Invalid:
			k = kInvalid
		case Snake:
			k = kSnake
		case Ladder:
			k = kLadder
		case Goal:
			k = kGoal
		}
		code = code*numKinds + k
	}
	return code
}

// Step does action a (dice value a+1).
func (d *Dynamic) Step(a int) Step {
	from := d.pos
	to, ev := Move(d.b, d.pos, a+1, false)
	d.pos = to
	done := ev == Goal
	r := d.Rewards.reward(ev) + d.Rewards.shape(from, to, d.b.N, done)
	return Step{State: d.State(), Reward: r, Done: done, Won: done,
		Info: Info{Dice: a + 1, From: from, Target: from + a + 1, To: to, Event: ev}}
}

// FeatureDim gives the size of the feature list.
func (d *Dynamic) FeatureDim() int { return LookDim }

// Features writes the numbers for the state now.
func (d *Dynamic) Features(dst []float64) { LookFeatures(d.b, d.pos, dst) }
