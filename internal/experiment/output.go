package experiment

import (
	"encoding/csv"
	"encoding/json"
	"fmt"
	"os"
	"path/filepath"
	"sort"
	"strings"
	"sync"

	"github.com/ezzeldins/SudokuRL/internal/board"
)

// Out collects all results and writes them to files.
type Out struct {
	Dir    string
	mu     sync.Mutex
	curves map[string][][]string // suite -> CSV lines
	rows   []Row
	tables map[string]*Table
	boards map[string]*board.Board
	paths  map[string]map[string][]int
	order  []string // suites in the order they ran
}

// Table is a simple CSV table.
type Table struct {
	Header []string
	Rows   [][]string
}

// Add adds one line. Numbers are formatted with up to 4 decimals.
func (t *Table) Add(vals ...any) {
	line := make([]string, len(vals))
	for i, v := range vals {
		switch x := v.(type) {
		case float64:
			line[i] = fmt.Sprintf("%.4f", x)
		default:
			line[i] = fmt.Sprint(x)
		}
	}
	t.Rows = append(t.Rows, line)
}

// NewOut makes a collector that writes to dir.
func NewOut(dir string) *Out {
	return &Out{Dir: dir, curves: map[string][][]string{}, tables: map[string]*Table{},
		boards: map[string]*board.Board{}, paths: map[string]map[string][]int{}}
}

var curveHeader = []string{"suite", "board", "algo", "variant", "kind", "episode",
	"reward", "reward_sd", "moves", "moves_sd", "success", "success_sd", "eps"}

// AddCurve saves a learning curve. kind is "train" or "eval".
func (o *Out) AddCurve(suite, boardName, algo, variant, kind string, pts []Point) {
	o.mu.Lock()
	defer o.mu.Unlock()
	o.seen(suite)
	for _, p := range pts {
		o.curves[suite] = append(o.curves[suite], []string{suite, boardName, algo, variant, kind,
			fmt.Sprint(p.Episode), f4(p.Reward), f4(p.RewardSD), f4(p.Moves), f4(p.MovesSD),
			f4(p.Success), f4(p.SuccessSD), f4(p.Eps)})
	}
}

// AddRow saves one line of the summary.
func (o *Out) AddRow(r Row) {
	o.mu.Lock()
	defer o.mu.Unlock()
	o.seen(r.Suite)
	o.rows = append(o.rows, r)
}

// Table gives a named table. It makes it the first time.
func (o *Out) Table(name string, header ...string) *Table {
	o.mu.Lock()
	defer o.mu.Unlock()
	t, ok := o.tables[name]
	if !ok {
		t = &Table{Header: header}
		o.tables[name] = t
	}
	return t
}

// AddBoard saves a board, so the plots can draw it.
func (o *Out) AddBoard(b *board.Board) {
	o.mu.Lock()
	defer o.mu.Unlock()
	o.boards[b.Name] = b
}

// AddPath saves a list of squares (a path) for a board.
func (o *Out) AddPath(boardName, label string, squares []int) {
	o.mu.Lock()
	defer o.mu.Unlock()
	if o.paths[boardName] == nil {
		o.paths[boardName] = map[string][]int{}
	}
	o.paths[boardName][label] = squares
}

func (o *Out) seen(suite string) {
	for _, s := range o.order {
		if s == suite {
			return
		}
	}
	o.order = append(o.order, suite)
}

// Flush writes all files. Old files of the same suites are replaced.
func (o *Out) Flush() error {
	if err := os.MkdirAll(o.Dir, 0o755); err != nil {
		return err
	}
	for suite, lines := range o.curves {
		if err := writeCSV(filepath.Join(o.Dir, suite+"_curves.csv"), curveHeader, lines); err != nil {
			return err
		}
	}
	for name, t := range o.tables {
		if err := writeCSV(filepath.Join(o.Dir, name+".csv"), t.Header, t.Rows); err != nil {
			return err
		}
	}
	// summary.json keeps rows of suites from older runs, unless we ran them again.
	all := map[string][]Row{}
	if data, err := os.ReadFile(filepath.Join(o.Dir, "summary.json")); err == nil {
		_ = json.Unmarshal(data, &all)
	}
	fresh := map[string][]Row{}
	for _, r := range o.rows {
		fresh[r.Suite] = append(fresh[r.Suite], r)
	}
	for k, v := range fresh {
		all[k] = v
	}
	if err := writeJSON(filepath.Join(o.Dir, "summary.json"), all); err != nil {
		return err
	}
	if len(o.boards) > 0 {
		old := map[string]*board.Board{}
		if data, err := os.ReadFile(filepath.Join(o.Dir, "boards.json")); err == nil {
			_ = json.Unmarshal(data, &old)
		}
		for k, v := range o.boards {
			old[k] = v
		}
		if err := writeJSON(filepath.Join(o.Dir, "boards.json"), old); err != nil {
			return err
		}
	}
	if len(o.paths) > 0 {
		old := map[string]map[string][]int{}
		if data, err := os.ReadFile(filepath.Join(o.Dir, "paths.json")); err == nil {
			_ = json.Unmarshal(data, &old)
		}
		for k, v := range o.paths {
			old[k] = v
		}
		if err := writeJSON(filepath.Join(o.Dir, "paths.json"), old); err != nil {
			return err
		}
	}
	return os.WriteFile(filepath.Join(o.Dir, "summary.md"), []byte(markdown(all)), 0o644)
}

func writeCSV(path string, header []string, lines [][]string) error {
	f, err := os.Create(path)
	if err != nil {
		return err
	}
	defer f.Close()
	w := csv.NewWriter(f)
	w.Write(header)
	w.WriteAll(lines)
	w.Flush()
	return w.Error()
}

func writeJSON(path string, v any) error {
	data, err := json.MarshalIndent(v, "", "  ")
	if err != nil {
		return err
	}
	return os.WriteFile(path, data, 0o644)
}

func f4(x float64) string { return fmt.Sprintf("%.4f", x) }

// suiteTitles are the headings in summary.md.
var suiteTitles = map[string]string{
	"core":     "Core: 3 boards, all table algorithms (agent picks the dice)",
	"qvs":      "Q-Learning vs SARSA with constant epsilon",
	"stoch":    "Challenge 1 / Env B: random dice (agent may pass)",
	"shield":   "Challenge 2: one shield (random dice, no pass)",
	"dynamic":  "Challenge 3 / Env C: dynamic board (100 unseen boards)",
	"adapt":    "Challenge 3: adapt from board A to board B",
	"versus":   "Challenge 4: two players with capture",
	"dqn":      "Challenge 5: DQN vs table Q-Learning on bigger boards",
	"rewards":  "Challenge 6: reward design (Q-Learning)",
	"loops":    "Challenge 6: how often the spec rewards have a positive loop",
	"density":  "Q11: number of snakes and ladders (N=100)",
	"location": "Q11: place of the snakes (N=100)",
	"budget":   "Q12: number of training episodes (B100)",
	"size":     "Q13: board size",
}

// markdown makes the summary tables.
func markdown(all map[string][]Row) string {
	var sb strings.Builder
	sb.WriteString("# Results summary\n\nThis file is made by `dicerl experiment`. Do not edit it by hand.\n\n")
	sb.WriteString("Success, moves and reward come from tests of the greedy policy (no exploring) at the end of training. ")
	sb.WriteString("\"Converged\" is the mean episode of convergence (see REPORT.md), with the number of seeds that converged. ")
	sb.WriteString("\"Train\" columns are means over all training episodes (with exploring).\n\n")
	var suites []string
	for k := range all {
		suites = append(suites, k)
	}
	order := []string{"core", "qvs", "stoch", "shield", "dynamic", "adapt", "versus", "dqn", "rewards", "loops", "density", "location", "budget", "size"}
	rank := func(s string) int {
		for i, o := range order {
			if o == s {
				return i
			}
		}
		return 100
	}
	sort.Slice(suites, func(i, j int) bool { return rank(suites[i]) < rank(suites[j]) })
	for _, s := range suites {
		rows := all[s]
		title := suiteTitles[s]
		if title == "" {
			title = s
		}
		fmt.Fprintf(&sb, "## %s\n\n", title)
		// Extra columns: all keys used in this suite.
		keySet := map[string]bool{}
		for _, r := range rows {
			for k := range r.Extra {
				keySet[k] = true
			}
		}
		var keys []string
		for k := range keySet {
			keys = append(keys, k)
		}
		sort.Strings(keys)
		head := []string{"Board", "Algorithm", "Variant", "Success %", "Moves", "Reward", "Converged (ep)", "Train moves", "Train reward", "Train success %", "Time (s)"}
		head = append(head, keys...)
		sb.WriteString("| " + strings.Join(head, " | ") + " |\n")
		sb.WriteString("|" + strings.Repeat("---|", len(head)) + "\n")
		for _, r := range rows {
			conv := "-"
			if r.ConvN > 0 {
				conv = fmt.Sprintf("%.0f ± %.0f (%d/%d)", r.Conv, r.ConvSD, r.ConvN, r.Seeds)
			} else if r.Seeds > 0 {
				conv = fmt.Sprintf("no (0/%d)", r.Seeds)
			}
			cells := []string{r.Board, r.Algo, r.Variant,
				fmt.Sprintf("%.1f", 100*r.Success), pm(r.Moves, r.MovesSD), pm(r.Reward, r.RewardSD), conv,
				fmt.Sprintf("%.1f", r.TrainMoves), fmt.Sprintf("%.1f", r.TrainReward),
				fmt.Sprintf("%.1f", 100*r.TrainSuccess), fmt.Sprintf("%.2f", r.Seconds)}
			if r.Seeds == 0 { // baseline rows have no training
				for i := 6; i <= 10; i++ {
					cells[i] = "-"
				}
			}
			for _, k := range keys {
				if v, ok := r.Extra[k]; ok {
					cells = append(cells, fmt.Sprintf("%.3g", v))
				} else {
					cells = append(cells, "")
				}
			}
			sb.WriteString("| " + strings.Join(cells, " | ") + " |\n")
		}
		sb.WriteString("\n")
	}
	return sb.String()
}

func pm(m, sd float64) string {
	if sd == 0 {
		return fmt.Sprintf("%.1f", m)
	}
	return fmt.Sprintf("%.1f ± %.1f", m, sd)
}
