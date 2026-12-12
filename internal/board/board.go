// Package board has the game board: squares, snakes and ladders.
package board

import (
	"encoding/json"
	"fmt"
	"math/rand/v2"
	"os"
	"sort"
)

// Board is the game board. Squares go from 1 to N.
// A jump goes from a start square to an end square.
// If end > start, it is a ladder. If end < start, it is a snake.
type Board struct {
	Name  string      `json:"name"`
	N     int         `json:"n"`
	Seed  uint64      `json:"seed"`
	Jumps map[int]int `json:"jumps"`

	dest []int // dest[s] = where you go when you land on s
}

// Jump is one snake or one ladder.
type Jump struct {
	From, To int
}

// Len is the size of the jump. It is always positive.
func (j Jump) Len() int {
	if j.To > j.From {
		return j.To - j.From
	}
	return j.From - j.To
}

// New makes a board from a map of jumps.
func New(name string, n int, jumps map[int]int) *Board {
	b := &Board{Name: name, N: n, Jumps: map[int]int{}}
	for k, v := range jumps {
		b.Jumps[k] = v
	}
	b.build()
	return b
}

func (b *Board) build() {
	b.dest = make([]int, b.N+1)
	for s := range b.dest {
		b.dest[s] = s
	}
	for from, to := range b.Jumps {
		b.dest[from] = to
	}
}

// Dest says where you end when you land on square s.
func (b *Board) Dest(s int) int { return b.dest[s] }

// IsSnake says if square s has a snake head.
func (b *Board) IsSnake(s int) bool { return s >= 1 && s <= b.N && b.dest[s] < s }

// IsLadder says if square s has a ladder foot.
func (b *Board) IsLadder(s int) bool { return s >= 1 && s <= b.N && b.dest[s] > s }

// Snakes gives all snakes, sorted by start square.
func (b *Board) Snakes() []Jump { return b.list(func(f, t int) bool { return t < f }) }

// Ladders gives all ladders, sorted by start square.
func (b *Board) Ladders() []Jump { return b.list(func(f, t int) bool { return t > f }) }

func (b *Board) list(keep func(f, t int) bool) []Jump {
	var out []Jump
	for f, t := range b.Jumps {
		if keep(f, t) {
			out = append(out, Jump{f, t})
		}
	}
	sort.Slice(out, func(i, j int) bool { return out[i].From < out[j].From })
	return out
}

// IsEnd says if square s is the end of some jump.
func (b *Board) IsEnd(s int) bool {
	for _, t := range b.Jumps {
		if t == s {
			return true
		}
	}
	return false
}

// String gives a short text about the board.
func (b *Board) String() string {
	return fmt.Sprintf("%s (N=%d, %d snakes, %d ladders)", b.Name, b.N, len(b.Snakes()), len(b.Ladders()))
}

// Options says how to make a random board.
type Options struct {
	N       int
	Snakes  int
	Ladders int
	// SnakeZone puts snake heads only in a part of the board.
	// The values are fractions of N, for example 0.6 and 1.0 means "near the goal".
	// Zero values mean "anywhere".
	SnakeLo, SnakeHi   float64
	LadderLo, LadderHi float64
}

// Generate makes a random board. The same seed always gives the same board.
// Rules:
//   - no jump starts on square 1 or square N
//   - a square has at most one jump
//   - a jump end is never the start of another jump
//   - the goal can be reached when the agent picks the dice
func Generate(name string, opt Options, seed uint64) *Board {
	rng := rand.New(rand.NewPCG(seed, seed*7919+17))
	for try := 0; try < 10000; try++ {
		b, ok := tryGenerate(name, opt, rng)
		if ok && reachable(b) {
			b.Seed = seed
			return b
		}
	}
	panic(fmt.Sprintf("board: cannot make board %+v", opt))
}

func tryGenerate(name string, opt Options, rng *rand.Rand) (*Board, bool) {
	n := opt.N
	used := map[int]bool{} // squares used as start or end
	jumps := map[int]int{}
	minLen := max(2, n/15)
	maxLen := max(minLen+1, n/2)

	zone := func(lo, hi float64) (int, int) {
		if lo == 0 && hi == 0 {
			return 2, n - 1
		}
		a := max(2, int(lo*float64(n)))
		z := min(n-1, int(hi*float64(n)))
		return a, z
	}

	add := func(ladder bool) bool {
		lo, hi := zone(opt.SnakeLo, opt.SnakeHi)
		if ladder {
			lo, hi = zone(opt.LadderLo, opt.LadderHi)
		}
		for k := 0; k < 500; k++ {
			if hi < lo {
				return false
			}
			from := lo + rng.IntN(hi-lo+1)
			length := minLen + rng.IntN(maxLen-minLen+1)
			to := from - length
			if ladder {
				to = from + length
			}
			if to < 1 || to > n-1 || from == to {
				continue
			}
			if used[from] || used[to] {
				continue
			}
			jumps[from] = to
			used[from], used[to] = true, true
			return true
		}
		return false
	}
	for i := 0; i < opt.Ladders; i++ {
		if !add(true) {
			return nil, false
		}
	}
	for i := 0; i < opt.Snakes; i++ {
		if !add(false) {
			return nil, false
		}
	}
	return New(name, n, jumps), true
}

// reachable checks that the goal can be reached from square 1.
func reachable(b *Board) bool {
	seen := make([]bool, b.N+1)
	stack := []int{1}
	seen[1] = true
	for len(stack) > 0 {
		s := stack[len(stack)-1]
		stack = stack[:len(stack)-1]
		if s == b.N {
			return true
		}
		for d := 1; d <= 6; d++ {
			t := s + d
			if t > b.N {
				break
			}
			e := b.Dest(t)
			if !seen[e] {
				seen[e] = true
				stack = append(stack, e)
			}
		}
	}
	return false
}

// Preset gives one of the 3 boards from the project brief.
// name is "B30", "B50" or "B100".
func Preset(name string) (*Board, error) {
	switch name {
	case "B30", "30":
		return Generate("B30", Options{N: 30, Snakes: 3, Ladders: 3}, 3003), nil
	case "B50", "50":
		return Generate("B50", Options{N: 50, Snakes: 5, Ladders: 5}, 5005), nil
	case "B100", "100":
		return Generate("B100", Options{N: 100, Snakes: 8, Ladders: 8}, 10010), nil
	case "LOOP50":
		return LoopBoard(), nil
	}
	return nil, fmt.Errorf("unknown board %q (use B30, B50, B100 or LOOP50)", name)
}

// PresetNames lists the 3 main boards.
var PresetNames = []string{"B30", "B50", "B100"}

// LoopBoard is a hand-made board with a ladder inside a snake.
// You can go: 10 -> ladder -> 20, then 22 -> snake -> 8, then 10 again.
// We use it to show reward hacking.
func LoopBoard() *Board {
	return New("LOOP50", 50, map[int]int{
		10: 20, // ladder
		22: 8,  // snake: its tail (8) is before the ladder foot (10)
		27: 39, // ladder
		33: 18, // snake
		45: 30, // snake
		14: 3,  // snake
	})
}

// Loop is a cycle: walk from a snake tail to a ladder foot, climb,
// then walk to the snake head and fall back.
type Loop struct {
	Snake, Ladder Jump
}

// FindLoops finds every snake/ladder pair that makes a cycle.
// A cycle exists if the ladder foot is after the snake tail
// and the ladder top is before the snake head.
func (b *Board) FindLoops() []Loop {
	var out []Loop
	for _, s := range b.Snakes() {
		for _, l := range b.Ladders() {
			if l.From > s.To && l.To < s.From {
				out = append(out, Loop{s, l})
			}
		}
	}
	return out
}

// Save writes the board to a JSON file.
func (b *Board) Save(path string) error {
	data, err := json.MarshalIndent(b, "", "  ")
	if err != nil {
		return err
	}
	return os.WriteFile(path, data, 0o644)
}

// Load reads a board from a JSON file.
func Load(path string) (*Board, error) {
	data, err := os.ReadFile(path)
	if err != nil {
		return nil, err
	}
	var b Board
	if err := json.Unmarshal(data, &b); err != nil {
		return nil, err
	}
	if b.N < 7 {
		return nil, fmt.Errorf("board %s: N must be 7 or more", path)
	}
	for f, t := range b.Jumps {
		if f <= 1 || f >= b.N || t < 1 || t > b.N {
			return nil, fmt.Errorf("board %s: bad jump %d -> %d", path, f, t)
		}
	}
	b.build()
	return &b, nil
}

// Get loads a preset name or a JSON file path.
func Get(nameOrPath string) (*Board, error) {
	if b, err := Preset(nameOrPath); err == nil {
		return b, nil
	}
	return Load(nameOrPath)
}
