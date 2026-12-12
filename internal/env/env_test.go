package env

import (
	"testing"

	"github.com/ezzeldins/SudokuRL/internal/board"
)

// A small hand-made board:
// ladder 3 -> 8, snake 9 -> 2, goal 12.
func tiny() *board.Board {
	return board.New("tiny", 12, map[int]int{3: 8, 9: 2})
}

func TestChooseRules(t *testing.T) {
	b := tiny()
	e := NewSingle(b, Config{Mode: Choose, Rewards: SpecRewards()}, 1)

	cases := []struct {
		from, dice, to int
		ev             Event
		r              float64
		done           bool
	}{
		{1, 1, 2, Normal, -1, false},
		{1, 2, 8, Ladder, 20, false},   // lands on 3, climbs to 8
		{8, 1, 2, Snake, -20, false},   // lands on 9, falls to 2
		{8, 4, 12, Goal, 100, true},    // exact goal
		{8, 5, 8, Invalid, -10, false}, // 13 is past the goal: stay
	}
	for _, c := range cases {
		e.Reset()
		e.pos = c.from
		st := e.Step(c.dice - 1)
		if st.Info.To != c.to || st.Info.Event != c.ev || st.Reward != c.r || st.Done != c.done {
			t.Errorf("from %d dice %d: got to=%d ev=%v r=%v done=%v, want to=%d ev=%v r=%v done=%v",
				c.from, c.dice, st.Info.To, st.Info.Event, st.Reward, st.Done, c.to, c.ev, c.r, c.done)
		}
	}
}

func TestLadderIntoGoal(t *testing.T) {
	b := board.New("g", 12, map[int]int{10: 12})
	to, ev := Move(b, 7, 3, false)
	if to != 12 || ev != Goal {
		t.Fatalf("ladder into goal: got %d %v", to, ev)
	}
}

func TestShieldBlocksSnake(t *testing.T) {
	b := tiny()
	e := NewSingle(b, Config{Mode: Random, Shield: true, Rewards: SpecRewards()}, 1)
	e.Reset()
	e.pos, e.roll = 8, 1 // next square 9 is a snake
	// action 1 is the shield move (no pass here)
	st := e.Step(1)
	if st.Info.Event != Blocked || st.Info.To != 9 || e.ShieldLeft() != 0 || st.Reward != -1 {
		t.Fatalf("shield: got %+v reward %v shield %d", st.Info, st.Reward, e.ShieldLeft())
	}
	// Now no shield is left: the same move falls.
	e.pos, e.roll = 8, 1
	st = e.Step(1)
	if st.Info.Event != Snake || st.Info.To != 2 {
		t.Fatalf("no shield left: got %+v", st.Info)
	}
}

func TestEncodeDecode(t *testing.T) {
	e := NewSingle(tiny(), Config{Mode: Random, AllowPass: true, Shield: true, Rewards: SpecRewards()}, 1)
	for pos := 1; pos <= 12; pos++ {
		for r := 1; r <= 6; r++ {
			for sh := 0; sh <= 1; sh++ {
				s := e.Encode(pos, r, sh)
				p2, r2, s2 := e.Decode(s)
				if p2 != pos || r2 != r || s2 != sh || s >= e.NumStates() {
					t.Fatalf("encode/decode %d %d %d -> %d -> %d %d %d", pos, r, sh, s, p2, r2, s2)
				}
			}
		}
	}
}

func TestModelMatchesStep(t *testing.T) {
	b, _ := board.Preset("B30")
	e := NewSingle(b, Config{Mode: Random, AllowPass: true, Rewards: SpecRewards()}, 7)
	for s := 0; s < e.NumStates(); s++ {
		pos, _, _ := e.Decode(s)
		if pos == 0 || pos == b.N {
			continue
		}
		for a := 0; a < e.NumActions(); a++ {
			sum := 0.0
			for _, o := range e.Outcomes(s, a) {
				sum += o.P
			}
			if sum < 0.999999 || sum > 1.000001 {
				t.Fatalf("chances do not add to 1 at state %d action %d: %v", s, a, sum)
			}
		}
	}
}

func TestVersusCapture(t *testing.T) {
	b := board.New("v", 30, nil)
	v := NewVersus(b, OppRandom, SpecRewards(), 3)
	v.Reset()
	v.me, v.op = 5, 8
	st := v.Step(2) // 5 + 3 = 8: capture
	if !st.Info.Captured {
		t.Fatalf("expected a capture, got %+v", st.Info)
	}
}

func TestLocalCode(t *testing.T) {
	b := tiny()
	// From 7: 8 normal, 9 snake, 10 normal, 11 normal, 12 goal, 13 invalid.
	got := LocalCode(b, 7)
	want := 0
	for _, k := range []int{kInvalid, kGoal, kNormal, kNormal, kSnake, kNormal} {
		want = want*numKinds + k
	}
	if got != want {
		t.Fatalf("local code: got %d want %d", got, want)
	}
}
