package tui

import (
	"strings"

	"github.com/charmbracelet/lipgloss"
)

// pips[d] says where the dots are for dice value d (3x3 grid).
var pips = map[int][9]bool{
	1: {false, false, false, false, true, false, false, false, false},
	2: {true, false, false, false, false, false, false, false, true},
	3: {true, false, false, false, true, false, false, false, true},
	4: {true, false, true, false, false, false, true, false, true},
	5: {true, false, true, false, true, false, true, false, true},
	6: {true, false, true, true, false, true, true, false, true},
}

// diceFace draws a big dice. d = 0 draws an empty dice.
func diceFace(d int, c lipgloss.Color) string {
	dot := lipgloss.NewStyle().Foreground(c).Bold(true).Render("●")
	edge := lipgloss.NewStyle().Foreground(c)
	p := pips[d]
	row := func(i int) string {
		var sb strings.Builder
		sb.WriteString(edge.Render("│"))
		for j := 0; j < 3; j++ {
			sb.WriteString(" ")
			if p[i*3+j] {
				sb.WriteString(dot)
			} else {
				sb.WriteString(" ")
			}
		}
		sb.WriteString(" " + edge.Render("│"))
		return sb.String()
	}
	return strings.Join([]string{
		edge.Render("╭───────╮"),
		row(0), row(1), row(2),
		edge.Render("╰───────╯"),
	}, "\n")
}
