package board

import "testing"

func TestGenerateRules(t *testing.T) {
	for seed := uint64(1); seed < 200; seed++ {
		b := Generate("t", Options{N: 100, Snakes: 8, Ladders: 8}, seed)
		if len(b.Snakes()) != 8 || len(b.Ladders()) != 8 {
			t.Fatalf("seed %d: wrong count", seed)
		}
		for f, to := range b.Jumps {
			if f <= 1 || f >= b.N {
				t.Fatalf("seed %d: jump starts at %d", seed, f)
			}
			if _, ok := b.Jumps[to]; ok {
				t.Fatalf("seed %d: jump end %d is a jump start", seed, to)
			}
		}
		if b.Distances()[1] < 0 {
			t.Fatalf("seed %d: goal not reachable", seed)
		}
	}
}

func TestSameSeedSameBoard(t *testing.T) {
	a, _ := Preset("B50")
	b, _ := Preset("B50")
	if len(a.Jumps) != len(b.Jumps) {
		t.Fatal("different boards")
	}
	for k, v := range a.Jumps {
		if b.Jumps[k] != v {
			t.Fatal("different boards")
		}
	}
}

func TestBFS(t *testing.T) {
	// No jumps: from 1 to 13 needs 12 squares, so 2 moves of 6.
	b := New("plain", 13, nil)
	if d := b.Distances()[1]; d != 2 {
		t.Fatalf("plain board: got %d moves, want 2", d)
	}
	// Ladder 2 -> 19 on N=20: one move to 2 (climb to 19), then one move of 1.
	// Without the ladder it needs 4 moves.
	b = New("ladder", 20, map[int]int{2: 19})
	path := b.ShortestPath()
	if len(path) != 2 || path[0].To != 19 {
		t.Fatalf("ladder board: got path %+v", path)
	}
}

func TestLoops(t *testing.T) {
	if len(LoopBoard().FindLoops()) == 0 {
		t.Fatal("loop board has no loop")
	}
	if len(New("plain", 30, nil).FindLoops()) != 0 {
		t.Fatal("plain board has a loop")
	}
}
