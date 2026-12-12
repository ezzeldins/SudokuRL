package board

// Edge is one move on the board when the agent picks the dice.
type Edge struct {
	Dice     int
	From, To int // To is after the snake or ladder
}

// Distances gives the smallest number of moves from each square to
// the goal, when the agent picks the dice. The value -1 means
// "you cannot reach the goal from here".
// We use BFS (breadth first search) from the goal on the reversed graph.
func (b *Board) Distances() []int {
	n := b.N
	rev := make([][]int, n+1) // rev[e] = squares that can go to e in one move
	for s := 1; s < n; s++ {
		for d := 1; d <= 6; d++ {
			t := s + d
			if t > n {
				break
			}
			e := b.Dest(t)
			rev[e] = append(rev[e], s)
		}
	}
	dist := make([]int, n+1)
	for i := range dist {
		dist[i] = -1
	}
	dist[n] = 0
	queue := []int{n}
	for len(queue) > 0 {
		e := queue[0]
		queue = queue[1:]
		for _, s := range rev[e] {
			if dist[s] == -1 {
				dist[s] = dist[e] + 1
				queue = append(queue, s)
			}
		}
	}
	return dist
}

// ShortestPath gives a shortest list of moves from square 1 to the goal.
// When two dice values are equally good, it takes the bigger one.
func (b *Board) ShortestPath() []Edge {
	dist := b.Distances()
	return b.PathFrom(1, dist)
}

// PathFrom follows the BFS distances from square s.
func (b *Board) PathFrom(s int, dist []int) []Edge {
	var path []Edge
	if dist[s] < 0 {
		return nil
	}
	for s != b.N {
		best := -1
		for d := 6; d >= 1; d-- {
			t := s + d
			if t > b.N {
				continue
			}
			e := b.Dest(t)
			if dist[e] >= 0 && dist[e] == dist[s]-1 {
				best = d
				break
			}
		}
		e := b.Dest(s + best)
		path = append(path, Edge{Dice: best, From: s, To: e})
		s = e
	}
	return path
}

// BFSAction gives the best dice value at square s, using the BFS distances.
// It gives 0 if there is no good move.
func (b *Board) BFSAction(s int, dist []int) int {
	for d := 6; d >= 1; d-- {
		t := s + d
		if t > b.N {
			continue
		}
		e := b.Dest(t)
		if dist[e] >= 0 && dist[e] == dist[s]-1 {
			return d
		}
	}
	return 0
}
