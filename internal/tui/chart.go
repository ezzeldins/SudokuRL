package tui

import (
	"fmt"
	"math"
	"strings"

	"github.com/charmbracelet/lipgloss"
)

// Series is one line in a chart.
type Series struct {
	Name  string
	Color lipgloss.Color
	Y     []float64
}

// braille dot bits: bit[x][y] for a 2x4 dot cell.
var brailleBit = [2][4]rune{{0x01, 0x02, 0x04, 0x40}, {0x08, 0x10, 0x20, 0x80}}

// lineChart draws lines with braille dots. Each text cell has 2x4 dots,
// so the lines look smooth. w and h are the size of the plot area in cells.
// If fixed is true, the y range is lo..hi, else it comes from the data.
func lineChart(title string, series []Series, w, h int, fixed bool, lo, hi float64) string {
	w, h = max(10, w), max(3, h)
	if !fixed {
		lo, hi = math.Inf(1), math.Inf(-1)
		for _, s := range series {
			for _, v := range s.Y {
				if !math.IsNaN(v) {
					lo, hi = min(lo, v), max(hi, v)
				}
			}
		}
		if math.IsInf(lo, 0) {
			lo, hi = 0, 1
		}
		// A flat line needs some room, or a change of 1 looks like a big jump.
		if span := max(2, 0.05*max(math.Abs(lo), math.Abs(hi))); hi-lo < span {
			mid := (hi + lo) / 2
			lo, hi = mid-span/2, mid+span/2
		}
	}
	pw, ph := w*2, h*4
	cells := make([][]rune, h)
	owner := make([][]int, h)
	for i := range cells {
		cells[i] = make([]rune, w)
		owner[i] = make([]int, w)
		for j := range owner[i] {
			owner[i][j] = -1
		}
	}
	set := func(px, py, si int) {
		if px < 0 || px >= pw || py < 0 || py >= ph {
			return
		}
		cy, cx := py/4, px/2
		cells[cy][cx] |= brailleBit[px%2][py%4]
		owner[cy][cx] = si
	}
	toPY := func(v float64) int {
		f := (v - lo) / (hi - lo)
		return ph - 1 - int(math.Round(f*float64(ph-1)))
	}
	for si, s := range series {
		n := len(s.Y)
		if n == 0 {
			continue
		}
		prev := -1
		for px := 0; px < pw; px++ {
			// Mean of the data that falls in this dot column.
			a := px * n / pw
			b := max(a+1, (px+1)*n/pw)
			if n < pw {
				// Few points: stretch them out.
				a = int(float64(px) * float64(n-1) / float64(pw-1))
				b = a + 1
			}
			sum, k := 0.0, 0
			for i := a; i < b && i < n; i++ {
				if !math.IsNaN(s.Y[i]) {
					sum += s.Y[i]
					k++
				}
			}
			if k == 0 {
				continue
			}
			py := toPY(min(hi, max(lo, sum/float64(k))))
			if prev >= 0 {
				// Fill the gap so the line has no holes.
				step := 1
				if py < prev {
					step = -1
				}
				for y := prev; y != py; y += step {
					set(px, y, si)
				}
			}
			set(px, py, si)
			prev = py
		}
	}
	// Axis labels.
	// The number of decimals comes from the range, so the 3 labels are different.
	label := func(v float64) string {
		switch {
		case math.Abs(v) >= 1000 && hi-lo >= 2000:
			return fmt.Sprintf("%.0fk", v/1000)
		case hi-lo >= 20:
			return fmt.Sprintf("%.0f", v)
		case hi-lo >= 2:
			return fmt.Sprintf("%.1f", v)
		default:
			return fmt.Sprintf("%.2f", v)
		}
	}
	lw := max(len(label(hi)), len(label(lo)), len(label((hi+lo)/2)), 4)
	var sb strings.Builder
	if title != "" {
		sb.WriteString(sHeading.Render(title))
		var legend []string
		if len(series) > 1 {
			for _, s := range series {
				legend = append(legend, lipgloss.NewStyle().Foreground(s.Color).Render("━ "+s.Name))
			}
			sb.WriteString("  " + strings.Join(legend, "  "))
		}
		sb.WriteString("\n")
	}
	for y := 0; y < h; y++ {
		lab := ""
		switch y {
		case 0:
			lab = label(hi)
		case h - 1:
			lab = label(lo)
		case h / 2:
			lab = label((hi + lo) / 2)
		}
		sb.WriteString(sFaint.Render(fmt.Sprintf("%*s ┤", lw, lab)))
		for x := 0; x < w; x++ {
			r := cells[y][x]
			if r == 0 {
				sb.WriteString(" ")
				continue
			}
			c := series[owner[y][x]].Color
			sb.WriteString(lipgloss.NewStyle().Foreground(c).Render(string(0x2800 + r)))
		}
		sb.WriteString("\n")
	}
	sb.WriteString(sFaint.Render(fmt.Sprintf("%*s └%s", lw, "", strings.Repeat("─", max(0, w-9))+" episodes")))
	return sb.String()
}

// smooth gives the running mean over a window.
func smooth(y []float64, win int) []float64 {
	out := make([]float64, len(y))
	sum := 0.0
	for i, v := range y {
		sum += v
		if i >= win {
			sum -= y[i-win]
		}
		out[i] = sum / float64(min(i+1, win))
	}
	return out
}
