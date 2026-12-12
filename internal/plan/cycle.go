package plan

import "github.com/ezzeldins/SudokuRL/internal/env"

// PositiveCycle looks for a loop of moves that gives more than 0 reward
// in total, when the agent picks the dice. If such a loop exists, an
// agent that wants the most reward may walk the loop forever and never
// finish the game (reward hacking).
//
// It uses the Bellman-Ford method: if values still grow after N rounds,
// there is a loop with positive reward. It gives the squares of one loop,
// or nil if there is no loop.
func PositiveCycle(e *env.Single) []int {
	n := e.NumStates()
	type edge struct {
		from, to int
		w        float64
	}
	var edges []edge
	for s := 1; s < n; s++ {
		if e.Terminal(s) {
			continue
		}
		for a := 0; a < e.NumActions(); a++ {
			for _, o := range e.Outcomes(s, a) {
				if !o.Done {
					edges = append(edges, edge{s, o.S, o.R})
				}
			}
		}
	}
	dist := make([]float64, n)
	pred := make([]int, n)
	for i := range pred {
		pred[i] = -1
	}
	last := -1
	for round := 0; round < n; round++ {
		last = -1
		for _, ed := range edges {
			if dist[ed.from]+ed.w > dist[ed.to]+1e-9 {
				dist[ed.to] = dist[ed.from] + ed.w
				pred[ed.to] = ed.from
				last = ed.to
			}
		}
		if last == -1 {
			return nil
		}
	}
	// Walk back n times to be sure we are inside the loop.
	v := last
	for i := 0; i < n; i++ {
		v = pred[v]
	}
	loop := []int{v}
	for u := pred[v]; u != v; u = pred[u] {
		loop = append(loop, u)
	}
	// Reverse so the loop goes forward in time.
	for i, j := 0, len(loop)-1; i < j; i, j = i+1, j-1 {
		loop[i], loop[j] = loop[j], loop[i]
	}
	return loop
}
