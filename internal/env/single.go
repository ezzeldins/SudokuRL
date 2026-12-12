package env

import (
	"fmt"
	"math/rand/v2"

	"github.com/ezzeldins/SudokuRL/internal/board"
)

// Mode says who picks the dice value.
type Mode int

const (
	// Choose: the agent picks the dice value (1 to 6). This is the core game.
	Choose Mode = iota
	// Random: the game rolls the dice. The agent sees the roll and then acts.
	Random
)

func (m Mode) String() string {
	if m == Random {
		return "random"
	}
	return "choose"
}

// ActKind is the kind of an action in random dice mode.
type ActKind int

const (
	ActMove   ActKind = iota // move by the roll
	ActPass                  // do not move this turn
	ActShield                // move by the roll; if it is a snake, the shield stops it
)

func (k ActKind) String() string {
	return [...]string{"move", "pass", "shield"}[k]
}

// FeatKind says which numbers the DQN gets.
type FeatKind int

const (
	FeatLook   FeatKind = iota // position plus what each dice value does
	FeatOneHot                 // one 1 for the position, the rest 0
)

// Config sets up a one player game.
type Config struct {
	Mode      Mode
	AllowPass bool // random mode only: the agent may skip a turn
	Shield    bool // random mode only: the agent has one shield
	Rewards   Rewards
	Feat      FeatKind
}

// Single is the one player game.
type Single struct {
	cfg     Config
	b       *board.Board
	rng     *rand.Rand
	actions []ActKind

	pos    int
	roll   int
	shield int // how many shields are left (0 or 1)
}

// NewSingle makes a one player game.
func NewSingle(b *board.Board, cfg Config, seed uint64) *Single {
	if cfg.Mode == Choose && (cfg.Shield || cfg.AllowPass) {
		// In choose mode the agent can always avoid snakes,
		// so pass and shield are not needed.
		panic("env: pass and shield only work in random dice mode")
	}
	e := &Single{cfg: cfg, b: b, rng: NewRNG(seed)}
	if cfg.Mode == Random {
		e.actions = []ActKind{ActMove}
		if cfg.AllowPass {
			e.actions = append(e.actions, ActPass)
		}
		if cfg.Shield {
			e.actions = append(e.actions, ActShield)
		}
	}
	e.Reset()
	return e
}

// Config gives the game settings.
func (e *Single) Config() Config { return e.cfg }

// Board gives the board.
func (e *Single) Board() *board.Board { return e.b }

// SetBoard changes the board. The next Reset uses it.
func (e *Single) SetBoard(b *board.Board) { e.b = b }

// Actions gives the action kinds in random mode.
func (e *Single) Actions() []ActKind { return e.actions }

// NumActions gives the number of actions.
func (e *Single) NumActions() int {
	if e.cfg.Mode == Choose {
		return 6
	}
	return len(e.actions)
}

// NumStates gives the number of states.
func (e *Single) NumStates() int {
	n := e.b.N + 1
	if e.cfg.Mode == Choose {
		return n
	}
	if e.cfg.Shield {
		return n * 6 * 2
	}
	return n * 6
}

// Encode turns (position, roll, shields left) into one state number.
func (e *Single) Encode(pos, roll, shield int) int {
	if e.cfg.Mode == Choose {
		return pos
	}
	return (shield*(e.b.N+1)+pos)*6 + roll - 1
}

// Decode turns a state number back into (position, roll, shields left).
func (e *Single) Decode(s int) (pos, roll, shield int) {
	if e.cfg.Mode == Choose {
		return s, 0, 0
	}
	roll = s%6 + 1
	s /= 6
	return s % (e.b.N + 1), roll, s / (e.b.N + 1)
}

// Reset starts a new game at square 1.
func (e *Single) Reset() int {
	e.pos = 1
	e.shield = 0
	if e.cfg.Shield {
		e.shield = 1
	}
	e.roll = 0
	if e.cfg.Mode == Random {
		e.roll = 1 + e.rng.IntN(6)
	}
	return e.State()
}

// State gives the state number now.
func (e *Single) State() int { return e.Encode(e.pos, e.roll, e.shield) }

// Pos gives the square of the agent.
func (e *Single) Pos() int { return e.pos }

// Roll gives the dice roll the agent sees (random mode).
func (e *Single) Roll() int { return e.roll }

// ShieldLeft gives the number of shields left.
func (e *Single) ShieldLeft() int { return e.shield }

// Step does action a.
func (e *Single) Step(a int) Step {
	from := e.pos
	to, ev, info := e.apply(e.pos, e.roll, e.shield, a)
	e.pos = to
	if info.Shield {
		e.shield = 0
	}
	done := ev == Goal
	r := e.cfg.Rewards.reward(ev) + e.cfg.Rewards.shape(from, to, e.b.N, done)
	if e.cfg.Mode == Random && !done {
		e.roll = 1 + e.rng.IntN(6)
	}
	return Step{State: e.State(), Reward: r, Done: done, Won: done, Info: info}
}

// apply works out one action. It does not change the game.
func (e *Single) apply(pos, roll, shield, a int) (int, Event, Info) {
	if e.cfg.Mode == Choose {
		if a < 0 || a > 5 {
			panic(fmt.Sprintf("env: bad action %d", a))
		}
		to, ev := Move(e.b, pos, a+1, false)
		return to, ev, Info{Dice: a + 1, From: pos, Target: pos + a + 1, To: to, Event: ev}
	}
	switch e.actions[a] {
	case ActPass:
		return pos, Pass, Info{Dice: roll, From: pos, Target: pos, To: pos, Event: Pass}
	case ActShield:
		// The shield is used up only when it really stops a snake.
		t := pos + roll
		use := shield > 0 && t <= e.b.N && e.b.IsSnake(t)
		to, ev := Move(e.b, pos, roll, use)
		return to, ev, Info{Dice: roll, From: pos, Target: t, To: to, Event: ev, Shield: use}
	default:
		to, ev := Move(e.b, pos, roll, false)
		return to, ev, Info{Dice: roll, From: pos, Target: pos + roll, To: to, Event: ev}
	}
}

// ---- Model: the exact rules, for value iteration ----

// Outcome is one possible result of an action.
type Outcome struct {
	P    float64 // chance of this result
	S    int     // next state
	R    float64 // reward
	Done bool
}

// Model gives the exact chances and rewards of the game.
// Planning methods (like value iteration) use it. RL agents do not.
type Model interface {
	NumStates() int
	NumActions() int
	Start() []Outcome
	Outcomes(s, a int) []Outcome
	Terminal(s int) bool
}

// Start gives the possible first states.
func (e *Single) Start() []Outcome {
	sh := 0
	if e.cfg.Shield {
		sh = 1
	}
	if e.cfg.Mode == Choose {
		return []Outcome{{P: 1, S: e.Encode(1, 0, 0)}}
	}
	out := make([]Outcome, 6)
	for r := 1; r <= 6; r++ {
		out[r-1] = Outcome{P: 1.0 / 6, S: e.Encode(1, r, sh)}
	}
	return out
}

// Terminal says if s is an end state.
func (e *Single) Terminal(s int) bool {
	pos, _, _ := e.Decode(s)
	return pos == e.b.N
}

// Outcomes gives all results of action a in state s.
func (e *Single) Outcomes(s, a int) []Outcome {
	pos, roll, shield := e.Decode(s)
	if pos == 0 || pos == e.b.N {
		return []Outcome{{P: 1, S: s, Done: true}}
	}
	to, ev, info := e.apply(pos, roll, shield, a)
	if info.Shield {
		shield = 0
	}
	done := ev == Goal
	r := e.cfg.Rewards.reward(ev) + e.cfg.Rewards.shape(pos, to, e.b.N, done)
	if e.cfg.Mode == Choose {
		return []Outcome{{P: 1, S: to, R: r, Done: done}}
	}
	if done {
		return []Outcome{{P: 1, S: e.Encode(to, 1, shield), R: r, Done: true}}
	}
	out := make([]Outcome, 6)
	for nr := 1; nr <= 6; nr++ {
		out[nr-1] = Outcome{P: 1.0 / 6, S: e.Encode(to, nr, shield), R: r}
	}
	return out
}

// ---- Features for the DQN ----

// LookDim is the size of the "look" feature list.
const LookDim = 1 + 6*6

// FeatureDim gives the size of the feature list.
func (e *Single) FeatureDim() int {
	if e.cfg.Feat == FeatOneHot {
		return e.b.N + 1
	}
	return LookDim
}

// Features writes the numbers for the state now.
func (e *Single) Features(dst []float64) {
	if e.cfg.Feat == FeatOneHot {
		clear(dst)
		dst[e.pos] = 1
		return
	}
	LookFeatures(e.b, e.pos, dst)
}

// LookFeatures writes the position and, for each dice value,
// where it goes and what kind of square it is.
func LookFeatures(b *board.Board, pos int, dst []float64) {
	n := float64(b.N)
	dst[0] = float64(pos) / n
	for d := 1; d <= 6; d++ {
		to, ev := Move(b, pos, d, false)
		k := 1 + (d-1)*6
		dst[k] = float64(to) / n
		dst[k+1] = float64(to-pos) / n
		dst[k+2] = b2f(ev == Invalid)
		dst[k+3] = b2f(ev == Snake)
		dst[k+4] = b2f(ev == Ladder)
		dst[k+5] = b2f(ev == Goal)
	}
}

func b2f(b bool) float64 {
	if b {
		return 1
	}
	return 0
}
