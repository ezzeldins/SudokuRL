package tui

import (
	"strings"
	"testing"

	"github.com/charmbracelet/lipgloss"
)

// TestDumpScreens draws every screen once. It checks that nothing panics
// and that no line is wider than the window.
func TestDumpScreens(t *testing.T) {
	screens := []string{"menu", "settings", "board", "demo", "play", "play-trained", "train", "policy", "compare"}
	for _, sc := range screens {
		out, err := Dump(sc, "B30", "", "", 140, 42)
		if err != nil {
			t.Fatalf("%s: %v", sc, err)
		}
		checkWidth(t, sc, out, 140)
	}
}

// TestDumpModes draws the play and train screens in every game mode.
func TestDumpModes(t *testing.T) {
	if testing.Short() {
		t.Skip("slow")
	}
	for _, mode := range modeNames {
		for _, sc := range []string{"play", "train"} {
			out, err := Dump(sc, "B30", mode, "", 140, 42)
			if err != nil {
				t.Fatalf("%s/%s: %v", mode, sc, err)
			}
			checkWidth(t, mode+"/"+sc, out, 140)
		}
	}
}

func checkWidth(t *testing.T, name, out string, w int) {
	t.Helper()
	for i, line := range strings.Split(out, "\n") {
		if lw := lipgloss.Width(line); lw > w {
			t.Errorf("%s: line %d is %d wide (window is %d)", name, i+1, lw, w)
		}
	}
}
