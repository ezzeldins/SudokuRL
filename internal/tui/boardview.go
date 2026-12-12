package tui

import (
	"fmt"
	"strings"

	"github.com/charmbracelet/lipgloss"

	"github.com/ezzeldins/SudokuRL/internal/board"
)

// overlay is extra info to draw on each square (from the agent).
type overlay struct {
	label []string  // short text per square, for example "→4"
	value []float64 // value per square, for the heat colors
	ok    []bool    // true if the square has a value
}

func newOverlay(n int) *overlay {
	return &overlay{label: make([]string, n+1), value: make([]float64, n+1), ok: make([]bool, n+1)}
}

// marks are the tokens and highlights on the board.
type marks struct {
	agent, opp int
	trail      []int        // last squares of the agent
	path       map[int]bool // squares on a path (for example the BFS path)
}

// boardCols gives how many squares go in one row.
func boardCols(n int) int {
	switch {
	case n <= 36:
		return 6
	case n <= 150:
		return 10
	}
	return 20
}

// boardWidth gives the width of the board drawing.
func boardWidth(n int, compact bool) int {
	if compact {
		return boardCols(n) * 5
	}
	return boardCols(n) * 9
}

// renderBoard draws the board as a grid. Square 1 is at the bottom left,
// and the rows go left-right, then right-left (like a real board).
func renderBoard(b *board.Board, m marks, ov *overlay, compact bool) string {
	cols := boardCols(b.N)
	rows := (b.N + cols - 1) / cols
	trail := map[int]bool{}
	for _, t := range m.trail {
		trail[t] = true
	}
	ends := map[int]int{} // jump end -> +1 ladder, -1 snake
	for f, t := range b.Jumps {
		if t > f {
			ends[t] = 1
		} else {
			ends[t] = -1
		}
	}
	lo, hi := 0.0, 0.0
	if ov != nil {
		first := true
		for s := 1; s <= b.N; s++ {
			if ov.ok[s] {
				if first {
					lo, hi, first = ov.value[s], ov.value[s], false
				}
				lo, hi = min(lo, ov.value[s]), max(hi, ov.value[s])
			}
		}
	}
	var lines []string
	for r := rows - 1; r >= 0; r-- {
		var top, bot []string
		for c := 0; c < cols; c++ {
			idx := c
			if r%2 == 1 {
				idx = cols - 1 - c
			}
			s := r*cols + idx + 1
			if s > b.N {
				w := 8
				if compact {
					w = 4
				}
				top = append(top, strings.Repeat(" ", w))
				bot = append(bot, strings.Repeat(" ", w))
				continue
			}
			t, bt := cell(b, s, r, c, m, ov, trail, ends, lo, hi, compact)
			top = append(top, t)
			bot = append(bot, bt)
		}
		lines = append(lines, strings.Join(top, " "))
		if !compact {
			lines = append(lines, strings.Join(bot, " "))
			if r > 0 {
				lines = append(lines, "")
			}
		}
	}
	return strings.Join(lines, "\n")
}

func cell(b *board.Board, s, r, c int, m marks, ov *overlay, trail map[int]bool, ends map[int]int, lo, hi float64, compact bool) (string, string) {
	bg := bgA
	if (r+c)%2 == 1 {
		bg = bgB
	}
	fg := cText
	label := ""
	switch {
	case s == b.N:
		bg, label = bgGoal, "GOAL"
	case b.IsLadder(s):
		bg, label = bgLadder, fmt.Sprintf("▲%d", b.Dest(s))
	case b.IsSnake(s):
		bg, label = bgSnake, fmt.Sprintf("▼%d", b.Dest(s))
	case s == 1:
		bg, label = bgStart, "GO"
	default:
		if ov != nil && ov.ok[s] && hi > lo {
			k := int((ov.value[s] - lo) / (hi - lo) * float64(len(heat)-1))
			bg = heat[max(0, min(len(heat)-1, k))]
		} else if m.path[s] {
			bg = lipgloss.Color("#3730A3")
		}
	}
	switch ends[s] {
	case 1:
		fg = lipgloss.Color("#86EFAC")
	case -1:
		fg = lipgloss.Color("#FCA5A5")
	}
	base := lipgloss.NewStyle().Background(bg).Foreground(fg)

	// Tokens and policy text.
	var tok []string
	if m.agent == s {
		tok = append(tok, lipgloss.NewStyle().Background(bg).Foreground(cAccent).Bold(true).Render("●"))
	}
	if m.opp == s {
		tok = append(tok, lipgloss.NewStyle().Background(bg).Foreground(cOpp).Bold(true).Render("◆"))
	}

	if compact {
		mark := " "
		switch {
		case len(tok) > 0:
			mark = ""
		case s == b.N:
			mark = "★"
		case b.IsLadder(s):
			mark = "▲"
		case b.IsSnake(s):
			mark = "▼"
		case trail[s]:
			mark = "·"
		}
		num := base.Render(fmt.Sprintf("%3d", s))
		if len(tok) > 0 {
			return num + tok[0], ""
		}
		return num + base.Render(mark), ""
	}

	top := base.Render(fmt.Sprintf("%3d ", s)) + base.Bold(true).Render(fmt.Sprintf("%-4s", label))
	// Second line, 8 columns.
	var mid string
	switch {
	case len(tok) > 0:
		inner := strings.Join(tok, base.Render(" "))
		w := 2*len(tok) - 1
		left := (8 - w) / 2
		mid = base.Render(strings.Repeat(" ", left)) + inner + base.Render(strings.Repeat(" ", 8-w-left))
	case ov != nil && ov.label[s] != "":
		mid = base.Foreground(lipgloss.Color("#F9FAFB")).Render(fmt.Sprintf("  %-6s", ov.label[s]))
	case trail[s]:
		mid = base.Foreground(cAccent).Render("   ··   ")
	default:
		mid = base.Render("        ")
	}
	return top, mid
}

// legend explains the colors.
func legend() string {
	sw := func(bg lipgloss.Color, txt string) string {
		return lipgloss.NewStyle().Background(bg).Foreground(cText).Render(" " + txt + " ")
	}
	return strings.Join([]string{
		sw(bgLadder, "▲ ladder") + " " + sw(bgSnake, "▼ snake") + " " + sw(bgGoal, "GOAL"),
		sAgent.Render("●") + sMuted.Render(" agent  ") + sOpp.Render("◆") + sMuted.Render(" other player  ") + sAgent.Render("··") + sMuted.Render(" trail"),
	}, "\n")
}

// heatLegend explains the heat colors.
func heatLegend() string {
	var sb strings.Builder
	sb.WriteString(sMuted.Render("low value "))
	for _, c := range heat {
		sb.WriteString(lipgloss.NewStyle().Background(c).Render("  "))
	}
	sb.WriteString(sMuted.Render(" high value"))
	return sb.String()
}
