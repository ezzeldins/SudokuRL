package tui

import (
	"fmt"
	"strings"

	"github.com/charmbracelet/lipgloss"
)

// Colors. They work on dark and on light terminals.
var (
	cPrimary = lipgloss.Color("#A78BFA") // violet
	cAccent  = lipgloss.Color("#38BDF8") // sky blue: the agent
	cOpp     = lipgloss.Color("#F472B6") // pink: the other player
	cLadder  = lipgloss.Color("#22C55E") // green
	cSnake   = lipgloss.Color("#EF4444") // red
	cGoal    = lipgloss.Color("#F59E0B") // amber
	cText    = lipgloss.Color("#E5E7EB")
	cMuted   = lipgloss.Color("#9CA3AF")
	cFaint   = lipgloss.Color("#6B7280")
	cBorder  = lipgloss.Color("#4B5563")

	// Cell backgrounds.
	bgA      = lipgloss.Color("#1F2937")
	bgB      = lipgloss.Color("#273244")
	bgLadder = lipgloss.Color("#14532D")
	bgSnake  = lipgloss.Color("#7F1D1D")
	bgGoal   = lipgloss.Color("#78350F")
	bgStart  = lipgloss.Color("#1E3A5F")
)

// heat goes from low (dark blue) to high (yellow-green), for Q values.
var heat = []lipgloss.Color{"#1E1B4B", "#1E3A8A", "#1D4ED8", "#0E7490", "#047857", "#4D7C0F", "#A16207"}

// Colors for algorithms in charts.
var seriesColors = []lipgloss.Color{"#38BDF8", "#F472B6", "#A3E635", "#FBBF24", "#C084FC", "#F87171"}

var (
	sTitle   = lipgloss.NewStyle().Bold(true).Foreground(cPrimary)
	sHeading = lipgloss.NewStyle().Bold(true).Foreground(cText)
	sMuted   = lipgloss.NewStyle().Foreground(cMuted)
	sFaint   = lipgloss.NewStyle().Foreground(cFaint)
	sGood    = lipgloss.NewStyle().Foreground(cLadder)
	sBad     = lipgloss.NewStyle().Foreground(cSnake)
	sGold    = lipgloss.NewStyle().Foreground(cGoal)
	sAgent   = lipgloss.NewStyle().Foreground(cAccent).Bold(true)
	sOpp     = lipgloss.NewStyle().Foreground(cOpp).Bold(true)
	sKey     = lipgloss.NewStyle().Foreground(cPrimary).Bold(true)
	sPanel   = lipgloss.NewStyle().Border(lipgloss.RoundedBorder()).BorderForeground(cBorder).Padding(0, 1)
	sSel     = lipgloss.NewStyle().Foreground(lipgloss.Color("#111827")).Background(cPrimary).Bold(true)
)

// panel draws a box with a title.
func panel(title, body string, width int) string {
	st := sPanel
	if width > 0 {
		st = st.Width(width - 2) // the border takes 2 columns
	}
	if title != "" {
		body = sHeading.Render(title) + "\n" + body
	}
	return st.Render(body)
}

// gradientText colors each letter, from color a to color b.
func gradientText(s string, cols []lipgloss.Color) string {
	var sb strings.Builder
	runes := []rune(s)
	for i, r := range runes {
		c := cols[i*len(cols)/max(1, len(runes))]
		sb.WriteString(lipgloss.NewStyle().Foreground(c).Bold(true).Render(string(r)))
	}
	return sb.String()
}

var titleGradient = []lipgloss.Color{"#38BDF8", "#60A5FA", "#818CF8", "#A78BFA", "#C084FC", "#E879F9", "#F472B6"}

// banner is the big title on the menu.
var bannerLines = []string{
	"██████╗ ██╗ ██████╗███████╗    ██████╗ ██╗     ",
	"██╔══██╗██║██╔════╝██╔════╝    ██╔══██╗██║     ",
	"██║  ██║██║██║     █████╗      ██████╔╝██║     ",
	"██║  ██║██║██║     ██╔══╝      ██╔══██╗██║     ",
	"██████╔╝██║╚██████╗███████╗    ██║  ██║███████╗",
	"╚═════╝ ╚═╝ ╚═════╝╚══════╝    ╚═╝  ╚═╝╚══════╝",
}

func banner() string {
	var lines []string
	for _, l := range bannerLines {
		lines = append(lines, gradientText(l, titleGradient))
	}
	return strings.Join(lines, "\n")
}

// keyHelp makes a help line like "space step · a auto · q quit".
func keyHelp(pairs ...string) string {
	var parts []string
	for i := 0; i+1 < len(pairs); i += 2 {
		parts = append(parts, sKey.Render(pairs[i])+" "+sMuted.Render(pairs[i+1]))
	}
	return strings.Join(parts, sFaint.Render("  ·  "))
}

// kv is a label and a value on one line.
func kv(label string, value any) string {
	return sMuted.Render(fmt.Sprintf("%-13s", label)) + " " + sHeading.Render(fmt.Sprint(value))
}

// bar draws a small bar for a value from 0 to 1.
func bar(v float64, width int, c lipgloss.Color) string {
	v = min(1, max(0, v))
	full := int(v*float64(width) + 0.5)
	return lipgloss.NewStyle().Foreground(c).Render(strings.Repeat("█", full)) +
		sFaint.Render(strings.Repeat("░", width-full))
}

// fit cuts or pads a string to a width (it ignores color codes).
func fit(s string, w int) string {
	return lipgloss.NewStyle().Width(w).MaxWidth(w).Render(s)
}
