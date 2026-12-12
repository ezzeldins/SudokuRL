// Package tui is the terminal app for the Smart Dice Board Game.
package tui

import (
	"fmt"
	"strings"
	"time"

	tea "github.com/charmbracelet/bubbletea"
	"github.com/charmbracelet/lipgloss"

	"github.com/ezzeldins/SudokuRL/internal/board"
	"github.com/ezzeldins/SudokuRL/internal/env"
	"github.com/ezzeldins/SudokuRL/internal/plan"
	"github.com/ezzeldins/SudokuRL/internal/rl"
	"github.com/ezzeldins/SudokuRL/internal/train"
)

type screen int

const (
	scrMenu screen = iota
	scrBoard
	scrPlay
	scrTrain
	scrCompare
	scrPolicy
	scrSettings
)

var menuItems = []struct {
	label, help string
	to          screen
}{
	{"Guided demo", "the 5 steps of the project demo, one after the other", scrBoard},
	{"Show the board", "squares, snakes, ladders, BFS path and best path", scrBoard},
	{"Play", "watch the random agent, the trained agent, BFS or the best policy", scrPlay},
	{"Train an agent", "watch the agent learn, live", scrTrain},
	{"Compare algorithms", "Q-Learning vs SARSA (and the others) on the same board", scrCompare},
	{"Policy view", "what the trained agent does on each square", scrPolicy},
	{"Settings", "board, game mode, algorithm, episodes, alpha, gamma, epsilon, reward", scrSettings},
	{"Quit", "", scrMenu},
}

var demoSteps = []string{"The board", "Random agent (before training)", "The agent learns", "Trained agent (after training)", "Q-Learning vs SARSA"}

type tickMsg time.Time

func tick() tea.Cmd {
	return tea.Tick(60*time.Millisecond, func(t time.Time) tea.Msg { return tickMsg(t) })
}

// model is the whole app state.
type model struct {
	w, h    int
	scr     screen
	menuIdx int
	setIdx  int
	cfg     config
	b       *board.Board
	demo    int // 0 = no demo, else step 1..5

	agent    rl.Learner
	agentEnv env.Env
	feat     bool
	agentKey string

	sess    *session
	cmp     []*session
	cmpKind string // "qs" or "all"

	g        *game
	auto     bool
	delay    time.Duration
	lastStep time.Time

	pathKind string // "bfs" or "best" on the board screen
	cursor   int    // square on the policy screen
	note     string
}

func newModel(boardName, mode, algo string) model {
	cfg := defaultConfig(boardName)
	if mode != "" {
		cfg.Mode = mode
	}
	if algo != "" {
		cfg.Algo = algo
	}
	m := model{cfg: cfg, w: 140, h: 45, delay: 350 * time.Millisecond, pathKind: "bfs", cursor: 1, cmpKind: "qs"}
	m.b = cfg.board()
	return m
}

// Run starts the app.
func Run(boardName, mode, algo string) error {
	p := tea.NewProgram(newModel(boardName, mode, algo), tea.WithAltScreen())
	_, err := p.Run()
	return err
}

func (m model) Init() tea.Cmd { return tick() }

func (m model) Update(msg tea.Msg) (tea.Model, tea.Cmd) {
	switch msg := msg.(type) {
	case tea.WindowSizeMsg:
		m.w, m.h = msg.Width, msg.Height
		return m, nil
	case tickMsg:
		m.onTick()
		return m, tick()
	case tea.KeyMsg:
		k := msg.String()
		if k == "ctrl+c" {
			m.stopAll()
			return m, tea.Quit
		}
		if m.demo > 0 {
			switch k {
			case "n":
				if m.demo < len(demoSteps) {
					m.gotoDemo(m.demo + 1)
				} else {
					m.demo = 0
					m.leave()
					m.scr = scrMenu
				}
				return m, nil
			case "backspace":
				if m.demo > 1 {
					m.gotoDemo(m.demo - 1)
				}
				return m, nil
			}
		}
		if k == "esc" && m.scr != scrMenu {
			m.leave()
			m.demo = 0
			m.scr = scrMenu
			return m, nil
		}
		switch m.scr {
		case scrMenu:
			return m.keyMenu(k)
		case scrBoard:
			if k == "v" {
				if m.pathKind == "bfs" {
					m.pathKind = "best"
				} else {
					m.pathKind = "bfs"
				}
			}
		case scrPlay:
			m.keyPlay(k)
		case scrTrain:
			m.keyTrain(k)
		case scrCompare:
			m.keyCompare(k)
		case scrPolicy:
			m.keyPolicy(k)
		case scrSettings:
			m.keySettings(k)
		}
	}
	return m, nil
}

// onTick runs autoplay and picks up finished training.
func (m *model) onTick() {
	if m.scr == scrPlay && m.auto && m.g != nil && time.Since(m.lastStep) >= m.delay {
		m.g.step()
		m.lastStep = time.Now()
		if m.g.done {
			m.lastStep = time.Now().Add(1200 * time.Millisecond) // wait a bit at the end
		}
		if m.g.stuck {
			m.auto = false // stop, so you can read why
		}
	}
	if m.sess != nil {
		v := m.sess.snapshot()
		if v.done && m.agentKey != m.cfg.key() && !m.sess.stop.Load() {
			m.agent, m.agentEnv, m.feat, m.agentKey = m.sess.l, m.sess.e, m.sess.feat, m.cfg.key()
		}
	}
}

func (m *model) stopAll() {
	if m.sess != nil && !m.sess.snapshot().done {
		m.sess.stop.Store(true)
	}
	for _, s := range m.cmp {
		s.stop.Store(true)
	}
}

// leave is called when we go away from a screen.
func (m *model) leave() {
	m.auto = false
	if m.scr == scrCompare {
		for _, s := range m.cmp {
			s.stop.Store(true)
		}
	}
}

func (m *model) gotoDemo(step int) {
	m.leave()
	m.demo = step
	switch step {
	case 1:
		m.scr = scrBoard
	case 2:
		m.startGame(polRandom)
		m.auto = true
		m.scr = scrPlay
	case 3:
		m.scr = scrTrain
		if m.sess == nil || m.agentKey != m.cfg.key() && m.sess.snapshot().done {
			m.startTraining(2)
		}
	case 4:
		m.scr = scrPlay
		if m.agent == nil {
			m.note = "The agent is still learning. Wait for step 3 to finish."
			m.startGame(polRandom)
		} else {
			m.startGame(polTrained)
		}
		m.auto = true
	case 5:
		m.scr = scrCompare
		m.startCompare("qs")
	}
}

func (m model) keyMenu(k string) (tea.Model, tea.Cmd) {
	switch k {
	case "up", "k":
		m.menuIdx = (m.menuIdx + len(menuItems) - 1) % len(menuItems)
	case "down", "j":
		m.menuIdx = (m.menuIdx + 1) % len(menuItems)
	case "q":
		m.stopAll()
		return m, tea.Quit
	case "enter", " ":
		item := menuItems[m.menuIdx]
		switch item.label {
		case "Quit":
			m.stopAll()
			return m, tea.Quit
		case "Guided demo":
			m.gotoDemo(1)
		case "Play":
			pol := polRandom
			if m.agent != nil && m.agentKey == m.cfg.key() {
				pol = polTrained
			}
			m.startGame(pol)
			m.scr = scrPlay
		case "Train an agent":
			if m.sess == nil || m.sess.cfg.key() != m.cfg.key() {
				m.startTraining(3)
			}
			m.scr = scrTrain
		case "Compare algorithms":
			m.startCompare(m.cmpKind)
			m.scr = scrCompare
		default:
			m.scr = item.to
		}
	}
	return m, nil
}

// ---------- play ----------

func (m *model) startGame(pol string) {
	m.note = ""
	var e env.Env
	feat := false
	var f func(rl.Obs) int
	switch pol {
	case polTrained:
		if m.agent == nil || m.agentKey != m.cfg.key() {
			m.note = "No trained agent for these settings yet. Press t to train one."
			pol = polRandom
		}
	}
	e = m.cfg.newEnv(m.b, uint64(time.Now().UnixNano()))
	sure := always
	switch pol {
	case polTrained:
		f, feat, sure = m.agent.Greedy, m.feat, surePolicy(m.agent)
	case polBFS:
		var ok bool
		if f, ok = bfsPolicyFor(e); !ok {
			m.note = "BFS only works when the agent picks the dice."
			pol = polRandom
		}
	case polBest:
		var ok bool
		if f, ok = bestPolicyFor(e, m.cfg.Gamma); !ok {
			m.note = "Value iteration needs a one player game with fixed board."
			pol = polRandom
		}
	}
	if pol == polRandom {
		f, sure = randomPolicy(e.NumActions(), uint64(time.Now().UnixNano())), nil
	}
	m.g = newGame(e, pol, f, sure, feat)
	m.lastStep = time.Now()
}

func (m *model) keyPlay(k string) {
	switch k {
	case " ":
		m.g.step()
	case "a":
		m.auto = !m.auto
	case "+", "=":
		m.delay = max(20*time.Millisecond, m.delay*2/3)
	case "-", "_":
		m.delay = min(2*time.Second, m.delay*3/2)
	case "r":
		m.g.reset()
	case "1":
		m.startGame(polRandom)
	case "2":
		m.startGame(polTrained)
	case "3":
		m.startGame(polBFS)
	case "4":
		m.startGame(polBest)
	case "t":
		m.startTraining(3)
		m.scr = scrTrain
	}
}

// ---------- train ----------

func (m *model) startTraining(speed int) {
	if m.sess != nil {
		m.sess.stop.Store(true)
	}
	algo := m.cfg.Algo
	if algo == "dqn" && !m.cfg.dqnOK() {
		algo = "qlearning"
		m.note = "DQN works only in choose and dynamic modes, so we use Q-Learning."
	}
	m.sess = newSession(m.cfg, algo, speed)
	m.sess.start()
}

func (m *model) keyTrain(k string) {
	if m.sess == nil {
		return
	}
	switch k {
	case " ":
		m.sess.paused.Store(!m.sess.paused.Load())
	case "+", "=":
		m.sess.speed.Store(min(int32(len(speeds)-1), m.sess.speed.Load()+1))
	case "-", "_":
		m.sess.speed.Store(max(0, m.sess.speed.Load()-1))
	case "f":
		m.sess.speed.Store(int32(len(speeds) - 1))
	case "r":
		m.startTraining(int(m.sess.speed.Load()))
	case "enter", "p":
		if m.sess.snapshot().done {
			m.onTick()
			m.startGame(polTrained)
			m.auto = true
			m.scr = scrPlay
		}
	}
}

// ---------- compare ----------

func (m *model) startCompare(kind string) {
	for _, s := range m.cmp {
		s.stop.Store(true)
	}
	m.cmpKind = kind
	algos := []string{"qlearning", "sarsa"}
	if kind == "all" {
		algos = rl.TabularNames
		if m.cfg.dqnOK() {
			algos = append(append([]string{}, algos...), "dqn")
		}
	}
	m.cmp = nil
	for _, a := range algos {
		s := newSession(m.cfg, a, len(speeds)-1)
		m.cmp = append(m.cmp, s)
		s.start()
	}
}

func (m *model) keyCompare(k string) {
	switch k {
	case "1":
		m.startCompare("qs")
	case "2":
		m.startCompare("all")
	case "e":
		switch m.cfg.Eps {
		case "decay":
			m.cfg.Eps = "0.1"
		case "0.1":
			m.cfg.Eps = "0.25"
		default:
			m.cfg.Eps = "decay"
		}
		m.startCompare(m.cmpKind)
	case "r":
		m.cfg.Seed++
		m.startCompare(m.cmpKind)
	}
}

// ---------- policy ----------

func (m *model) keyPolicy(k string) {
	cols := boardCols(m.b.N)
	switch k {
	case "right", "l":
		m.cursor = min(m.b.N, m.cursor+1)
	case "left", "h":
		m.cursor = max(1, m.cursor-1)
	case "up", "k":
		m.cursor = min(m.b.N, m.cursor+cols)
	case "down", "j":
		m.cursor = max(1, m.cursor-cols)
	case "t":
		m.startTraining(len(speeds) - 1)
		m.scr = scrTrain
	}
}

// ---------- settings ----------

type setting struct {
	name, help string
	values     []string
	get        func(c config) string
	set        func(c *config, v string)
}

var settings = []setting{
	{"Board", "B30/B50/B100 are the project boards. LOOP50 and TRAP200 have reward loops.",
		[]string{"B30", "B50", "B100", "LOOP50", "G200", "TRAP200"},
		func(c config) string { return c.Board }, func(c *config, v string) { c.Board = v }},
	{"Game mode", "Who picks the dice, and what the agent can do.",
		modeNames, func(c config) string { return c.Mode }, func(c *config, v string) { c.Mode = v }},
	{"Algorithm", "The learning method. DQN uses a small neural network.",
		[]string{"qlearning", "sarsa", "expsarsa", "mc", "doubleq", "dqn"},
		func(c config) string { return c.Algo }, func(c *config, v string) { c.Algo = v }},
	{"Episodes", "How many games the agent plays to learn.",
		[]string{"100", "300", "500", "1000", "1500", "3000", "5000", "10000", "20000"},
		func(c config) string { return fmt.Sprint(c.Episodes) }, func(c *config, v string) { fmt.Sscan(v, &c.Episodes) }},
	{"Alpha", "Learning rate: how much one step changes the Q table.",
		[]string{"0.05", "0.1", "0.2", "0.5"},
		func(c config) string { return fmt.Sprint(c.Alpha) }, func(c *config, v string) { fmt.Sscan(v, &c.Alpha) }},
	{"Gamma", "Discount: how much the agent cares about later rewards.",
		[]string{"0.9", "0.95", "0.99", "1"},
		func(c config) string { return fmt.Sprint(c.Gamma) }, func(c *config, v string) { fmt.Sscan(v, &c.Gamma) }},
	{"Epsilon", "Exploring: decay goes from 1 to 0.01. A number means it stays the same.",
		[]string{"decay", "0.1", "0.25"},
		func(c config) string { return c.Eps }, func(c *config, v string) { c.Eps = v }},
	{"Reward", "spec is the table from the brief. The others are tests (Challenge 6).",
		env.RewardNames, func(c config) string { return c.Reward }, func(c *config, v string) { c.Reward = v }},
	{"Opponent", "Only for the two player mode.",
		[]string{"greedy", "racer", "random"},
		func(c config) string { return c.Opp }, func(c *config, v string) { c.Opp = v }},
	{"Seed", "Random seed. The same seed gives the same results.",
		[]string{"1", "2", "3", "4", "5", "6", "7", "8", "9"},
		func(c config) string { return fmt.Sprint(c.Seed) }, func(c *config, v string) { fmt.Sscan(v, &c.Seed) }},
}

func (m *model) keySettings(k string) {
	s := settings[m.setIdx]
	cur := 0
	for i, v := range s.values {
		if v == s.get(m.cfg) {
			cur = i
		}
	}
	switch k {
	case "up", "k":
		m.setIdx = (m.setIdx + len(settings) - 1) % len(settings)
	case "down", "j":
		m.setIdx = (m.setIdx + 1) % len(settings)
	case "left", "h":
		s.set(&m.cfg, s.values[(cur+len(s.values)-1)%len(s.values)])
	case "right", "l", " ":
		s.set(&m.cfg, s.values[(cur+1)%len(s.values)])
	case "enter":
		m.scr = scrMenu
	}
	m.b = m.cfg.board()
	m.cursor = min(m.cursor, m.b.N)
}

// ---------- views ----------

func (m model) View() string {
	var body, help string
	switch m.scr {
	case scrMenu:
		body, help = m.viewMenu(), keyHelp("↑/↓", "move", "enter", "open", "q", "quit")
	case scrBoard:
		body, help = m.viewBoard(), keyHelp("v", "BFS path / best path", "esc", "menu")
	case scrPlay:
		body, help = m.viewPlay(), keyHelp("space", "step", "a", "auto play", "+/-", "speed", "r", "new game",
			"1", "random", "2", "trained", "3", "BFS", "4", "best", "t", "train", "esc", "menu")
	case scrTrain:
		body, help = m.viewTrain(), keyHelp("space", "pause", "+/-", "speed", "f", "max speed", "r", "restart",
			"enter", "play trained agent", "esc", "menu")
	case scrCompare:
		body, help = m.viewCompare(), keyHelp("1", "Q-Learning vs SARSA", "2", "all algorithms", "e", "epsilon",
			"r", "new seed", "esc", "menu")
	case scrPolicy:
		body, help = m.viewPolicy(), keyHelp("arrows", "move cursor", "t", "train", "esc", "menu")
	case scrSettings:
		body, help = m.viewSettings(), keyHelp("↑/↓", "choose", "←/→", "change", "enter", "done")
	}
	if m.demo > 0 {
		help = keyHelp("n", "next step", "backspace", "step back", "esc", "end demo") + sFaint.Render("  │  ") + help
	}
	out := m.header() + "\n" + body
	if m.note != "" {
		out += "\n" + sGold.Render("» "+m.note)
	}
	// Put the help line at the bottom of the window. It may need 2 lines.
	help = lipgloss.NewStyle().Width(max(20, m.w)).Render(help)
	lines := strings.Count(out, "\n") + 1
	if pad := m.h - lines - lipgloss.Height(help); pad > 0 {
		out += strings.Repeat("\n", pad)
	}
	return out + "\n" + help
}

func (m model) header() string {
	left := gradientText("DICE·RL", titleGradient) + sMuted.Render("  Smart Dice Board Game")
	right := sMuted.Render(fmt.Sprintf("%s · %s · %s · %d ep", m.b.Name, m.cfg.Mode, rl.PrettyName(m.cfg.Algo), m.cfg.Episodes))
	if m.demo > 0 {
		var dots []string
		for i := range demoSteps {
			if i < m.demo {
				dots = append(dots, sTitle.Render("●"))
			} else {
				dots = append(dots, sFaint.Render("○"))
			}
		}
		left += "   " + strings.Join(dots, " ") + "  " + sHeading.Render(fmt.Sprintf("Step %d/5: %s", m.demo, demoSteps[m.demo-1]))
	}
	gap := max(1, m.w-lipgloss.Width(left)-lipgloss.Width(right))
	return left + strings.Repeat(" ", gap) + right + "\n" + sFaint.Render(strings.Repeat("─", max(10, m.w)))
}

func (m model) compact() bool {
	return m.b.N > 150 || m.w < boardWidth(m.b.N, false)+44 || m.h < 3*((m.b.N+boardCols(m.b.N)-1)/boardCols(m.b.N))+8
}

func (m model) sideWidth() int {
	return max(36, m.w-boardWidth(m.b.N, m.compact())-3)
}

func (m model) viewMenu() string {
	var items []string
	for i, it := range menuItems {
		line := fmt.Sprintf(" %-20s ", it.label)
		if i == m.menuIdx {
			line = sSel.Render(" ▸"+line[1:]) + " " + sMuted.Render(it.help)
		} else {
			line = "  " + sHeading.Render(line[1:])
		}
		items = append(items, line)
	}
	sub := sMuted.Render("Learning to win with Reinforcement Learning  ·  Go + Bubble Tea")
	setText := strings.Join([]string{
		kv("Board", m.b.String()),
		kv("Game mode", m.cfg.Mode+"  "+sMuted.Render("("+modeText[m.cfg.Mode]+")")),
		kv("Algorithm", rl.PrettyName(m.cfg.Algo)),
		kv("Episodes", m.cfg.Episodes),
		kv("Alpha / Gamma", fmt.Sprintf("%.2f / %.2f", m.cfg.Alpha, m.cfg.Gamma)),
		kv("Epsilon", m.cfg.Eps),
		kv("Reward", m.cfg.Reward),
	}, "\n")
	trained := sFaint.Render("no trained agent yet")
	if m.agent != nil && m.agentKey == m.cfg.key() {
		trained = sGood.Render("a trained agent is ready")
	}
	left := panel("Menu", strings.Join(items, "\n"), 0)
	right := panel("Settings now", setText+"\n\n"+trained, 0)
	mini := renderBoard(m.b, marks{agent: 1}, nil, true)
	return "\n" + banner() + "\n" + sub + "\n\n" + sideBySide(2, left, lipgloss.JoinVertical(lipgloss.Left, right, mini))
}

// ---------- board screen ----------

func (m model) viewBoard() string {
	b := m.b
	e := env.NewSingle(b, env.Config{Mode: env.Choose, Rewards: m.cfg.rewards()}, 1)
	bfs := b.ShortestPath()
	vi := plan.ValueIteration(e, m.cfg.Gamma)
	bestSt, bestSteps := train.Play(e, func(o rl.Obs) int { return vi.Policy[o.S] }, 10*b.N, false, nil)
	path := map[int]bool{1: true}
	var pathText []string
	if m.pathKind == "bfs" {
		pathText = append(pathText, "1")
		for _, ed := range bfs {
			path[ed.To] = true
			pathText = append(pathText, stepText(b, ed.From, ed.Dice, ed.To))
		}
	} else {
		pathText = append(pathText, "1")
		for _, s := range bestSteps {
			path[s.Info.To] = true
			pathText = append(pathText, stepText(b, s.Info.From, s.Info.Dice, s.Info.To))
		}
	}
	bd := renderBoard(b, marks{agent: 1, path: path}, nil, m.compact())
	var lad, sn []string
	for _, l := range b.Ladders() {
		lad = append(lad, sGood.Render(fmt.Sprintf("%d→%d", l.From, l.To)))
	}
	for _, s := range b.Snakes() {
		sn = append(sn, sBad.Render(fmt.Sprintf("%d→%d", s.From, s.To)))
	}
	sw := m.sideWidth()
	info := strings.Join([]string{
		kv("Squares", fmt.Sprintf("1 to %d", b.N)),
		kv("Start / goal", fmt.Sprintf("square 1 / square %d", b.N)),
		kv("Actions", "dice value 1, 2, 3, 4, 5 or 6"),
		sMuted.Render("Ladders ") + strings.Join(lad, " "),
		sMuted.Render("Snakes  ") + strings.Join(sn, " "),
	}, "\n")
	bfsRet := 0.0
	{
		st, _ := train.Play(e, func(o rl.Obs) int { return max(0, b.BFSAction(o.S, b.Distances())-1) }, 10*b.N, false, nil)
		bfsRet = st.Reward
	}
	title := fmt.Sprintf("BFS shortest path: %d moves, reward %.0f", len(bfs), bfsRet)
	if m.pathKind == "best" {
		title = fmt.Sprintf("Best return path (value iteration): %d moves, reward %.0f", bestSt.Moves, bestSt.Reward)
	}
	pathBox := sMuted.Render(wrap(strings.Join(pathText, " "), sw-4))
	cmp := sMuted.Render(fmt.Sprintf("BFS: %d moves (reward %.0f)   best return: %d moves (reward %.0f)", len(bfs), bfsRet, bestSt.Moves, bestSt.Reward))
	if bestSt.Moves != len(bfs) {
		cmp += "\n" + sGold.Render("The paths are not the same! Ladders give +20, so a longer path can give more reward.")
	}
	if loop := plan.PositiveCycle(e); loop != nil {
		cmp += "\n" + sBad.Render(fmt.Sprintf("Warning: with the %q rewards a loop gives positive reward, so the best policy never finishes.", m.cfg.Reward))
	}
	rules := strings.Join([]string{
		"• Land on a ladder: go up, reward " + sGood.Render("+20"),
		"• Land on a snake: go down, reward " + sBad.Render("-20"),
		"• Normal square: reward " + sMuted.Render("-1"),
		"• Move past the goal: you stay, reward " + sBad.Render("-10"),
		"• Reach the goal: reward " + sGold.Render("+100") + ", the game ends",
	}, "\n")
	side := lipgloss.JoinVertical(lipgloss.Left,
		panel("Board "+b.Name, info, sw),
		panel(title, pathBox+"\n\n"+cmp, sw),
		panel("Rules (spec reward table)", rules, sw),
		legend(),
	)
	return sideBySide(2, bd, side)
}

func stepText(b *board.Board, from, dice, to int) string {
	t := from + dice
	switch {
	case b.IsLadder(t):
		return sGood.Render(fmt.Sprintf("─%d→%d▲%d", dice, t, to))
	case b.IsSnake(t):
		return sBad.Render(fmt.Sprintf("─%d→%d▼%d", dice, t, to))
	}
	return fmt.Sprintf("─%d→%d", dice, to)
}

// wrap breaks text into lines of at most w visible columns.
func wrap(s string, w int) string {
	return lipgloss.NewStyle().Width(max(10, w)).Render(s)
}

// ---------- play screen ----------

func (m model) viewPlay() string {
	if m.g == nil {
		return "no game"
	}
	g := m.g
	b := g.e.Board()
	mk := marks{agent: g.e.Pos(), trail: g.trail}
	if v, ok := g.e.(*env.Versus); ok {
		mk.opp = v.OppPos()
	}
	bd := renderBoard(b, mk, nil, m.compact())
	sw := m.sideWidth()
	status := sAgent.Render("playing")
	switch {
	case g.done && g.won:
		status = sGold.Render("★ reached the goal")
	case g.stuck:
		status = sBad.Render("✗ stuck, game stopped")
	case g.done:
		status = sBad.Render("✗ game over")
	}
	auto := "off"
	if m.auto {
		auto = fmt.Sprintf("on (%dms per move)", m.delay.Milliseconds())
	}
	bfsTxt := ""
	if _, ok := bfsPolicyFor(g.e); ok {
		bfsTxt = fmt.Sprintf("%d moves", b.Distances()[1])
	} else {
		bfsTxt = "not used in this mode"
	}
	avg := "-"
	if g.games > 0 {
		avg = fmt.Sprintf("%.1f moves, %d/%d won", float64(g.sumMoves)/float64(g.games), g.wins, g.games)
	}
	polShort := map[string]string{polRandom: "Random agent", polTrained: "Trained agent", polBFS: "BFS shortest path", polBest: "Best policy (VI)"}
	polSub := map[string]string{polRandom: "before training", polTrained: "after training", polBFS: "not RL", polBest: "not RL"}
	dc := cAccent
	if g.name == polRandom {
		dc = cMuted
	}
	top := strings.Join([]string{
		lipgloss.NewStyle().Foreground(dc).Bold(true).Render(polShort[g.name]) + " " + sMuted.Render("("+polSub[g.name]+")"),
		sMuted.Render("moves ") + sHeading.Render(fmt.Sprint(g.steps)) + sMuted.Render("  ·  reward ") + sHeading.Render(fmt.Sprintf("%.0f", g.reward)),
		status,
		sMuted.Render("auto play " + auto),
	}, "\n")
	stats := strings.Join([]string{
		kv("Mode", modeText[m.cfg.Mode]),
		kv("Games so far", avg),
		kv("BFS best", bfsTxt),
	}, "\n")
	head := sideBySide(2, diceFace(g.dice, dc), top) + "\n" + stats
	logH := max(5, m.h-24)
	lines := g.log
	if len(lines) > logH {
		lines = lines[len(lines)-logH:]
	}
	side := lipgloss.JoinVertical(lipgloss.Left,
		panel("Game", head, sw),
		panel("Moves", strings.Join(lines, "\n"), sw),
		legend(),
	)
	return sideBySide(2, bd, side)
}

// ---------- train screen ----------

func (m model) viewTrain() string {
	if m.sess == nil {
		return "no training"
	}
	s := m.sess
	v := s.snapshot()
	b := v.b
	sw := m.sideWidth()
	bd := renderBoard(b, marks{agent: v.pos, opp: v.opp}, v.ov, m.compact())
	prog := float64(v.ep) / float64(max(1, v.total))
	status := sAgent.Render("learning")
	if s.paused.Load() {
		status = sGold.Render("paused")
	}
	if v.done {
		status = sGood.Render("done ✓ (enter = watch it)")
	}
	win := min(100, max(1, len(v.rewards)))
	last := func(x []float64) float64 {
		if len(x) == 0 {
			return 0
		}
		sum := 0.0
		for _, y := range x[len(x)-win:] {
			sum += y
		}
		return sum / float64(win)
	}
	ev, evR := "-", "-"
	conv := "-"
	if len(v.evals) > 0 {
		e := v.evals[len(v.evals)-1]
		ev = fmt.Sprintf("%.0f%% win, %.1f moves", 100*e.Success, e.Moves)
		evR = fmt.Sprintf("%.1f", e.Reward)
		if c := train.Converged(v.evals, m.cfg.Mode == "choose"); c >= 0 && v.done {
			conv = fmt.Sprintf("episode %d", c)
		}
	}
	bfs := "-"
	if _, ok := bfsPolicyFor(s.e); ok {
		bfs = fmt.Sprintf("%d moves", b.Distances()[1])
	}
	stats := strings.Join([]string{
		bar(prog, sw-12, cPrimary) + sHeading.Render(fmt.Sprintf(" %3.0f%%", 100*prog)),
		kv("Status", status),
		kv("Algorithm", s.l.Name()),
		kv("Episode", fmt.Sprintf("%d / %d", v.ep, v.total)),
		kv("Epsilon", fmt.Sprintf("%.3f", v.eps)),
		kv("Speed", speedNames[s.speed.Load()]),
		kv("Last 100 games", fmt.Sprintf("reward %.1f, %.1f moves", last(v.rewards), last(v.moves))),
		kv("Last 100 wins", fmt.Sprintf("%.0f%%", 100*last(v.succ))),
		kv("Greedy test", ev),
		kv("Greedy reward", evR),
		kv("BFS best", bfs),
		kv("Converged at", conv),
		kv("Time", v.elapsed.Round(time.Millisecond*100)),
	}, "\n")
	cw := sw - 12
	ch := 5
	sm := max(1, len(v.rewards)/60)
	// In choose mode every game reaches the goal, so the success rate is flat.
	// There we show the greedy test instead.
	third := lineChart("Success rate (last games)", []Series{{"train", cLadder, smooth(v.succ, max(10, sm))}}, cw, ch, true, 0, 1)
	if m.cfg.Mode == "choose" || m.cfg.Mode == "dynamic" {
		var em []float64
		for _, e := range v.evals {
			em = append(em, e.Moves)
		}
		third = lineChart("Greedy test: moves (no exploring)", []Series{{"test", cLadder, em}}, cw, ch, false, 0, 0)
	}
	charts := strings.Join([]string{
		lineChart("Total reward per episode", []Series{{"train", cAccent, smooth(v.rewards, sm)}}, cw, ch, false, 0, 0),
		lineChart("Moves per episode", []Series{{"train", cGoal, smooth(v.moves, sm)}}, cw, ch, false, 0, 0),
		third,
	}, "\n")
	side := lipgloss.JoinVertical(lipgloss.Left,
		panel("Training", stats, sw),
		panel("", charts, sw),
		sMuted.Render("Board colors: value of each square (")+sMuted.Render("→d = best dice)"),
		heatLegend(),
	)
	return sideBySide(2, bd, side)
}

// ---------- compare screen ----------

func (m model) viewCompare() string {
	if len(m.cmp) == 0 {
		return "nothing to compare"
	}
	w := m.w - 4
	cw := (w - 12) / 2
	var rewards, evalMoves, evalRew, success, trainMoves []Series
	type rowT struct {
		name string
		v    view
		done bool
	}
	var rows []rowT
	for i, s := range m.cmp {
		v := s.snapshot()
		c := seriesColors[i%len(seriesColors)]
		sm := max(1, len(v.rewards)/80)
		rewards = append(rewards, Series{s.l.Name(), c, smooth(v.rewards, sm)})
		success = append(success, Series{s.l.Name(), c, smooth(v.succ, max(10, sm))})
		trainMoves = append(trainMoves, Series{s.l.Name(), c, smooth(v.moves, sm)})
		var em, er []float64
		for _, e := range v.evals {
			em = append(em, e.Moves)
			er = append(er, e.Reward)
		}
		evalMoves = append(evalMoves, Series{s.l.Name(), c, em})
		evalRew = append(evalRew, Series{s.l.Name(), c, er})
		rows = append(rows, rowT{s.l.Name(), v, v.done})
	}
	ch := max(4, (m.h-22)/2)
	top := sideBySide(2,
		lineChart("Training reward (with exploring)", rewards, cw, ch, false, 0, 0),
		lineChart("Greedy test: reward", evalRew, cw, ch, false, 0, 0))
	bot := sideBySide(2,
		lineChart("Training moves per episode", trainMoves, cw, ch, false, 0, 0),
		lineChart("Greedy test: moves", evalMoves, cw, ch, false, 0, 0))
	_ = success
	bfs := -1
	best := 0.0
	if _, ok := bfsPolicyFor(m.cmp[0].e); ok {
		bfs = m.b.Distances()[1]
		bp, _ := bestPolicyFor(m.cmp[0].cfg.newEnv(m.b, 1), m.cfg.Gamma)
		st, _ := train.Play(m.cmp[0].cfg.newEnv(m.b, 1), bp, 10*m.b.N, false, nil)
		best = st.Reward
	}
	head := fmt.Sprintf("%-16s %9s %9s %10s %9s %12s %10s %10s %8s", "Algorithm", "Progress", "Success", "Moves", "Reward", "Converged", "vs BFS", "Best?", "Time")
	lines := []string{sHeading.Render(head)}
	for i, r := range rows {
		c := seriesColors[i%len(seriesColors)]
		succ, mv, rw, conv, vsb, isBest := "-", "-", "-", "-", "-", "-"
		if n := len(r.v.evals); n > 0 {
			e := r.v.evals[n-1]
			succ = fmt.Sprintf("%.0f%%", 100*e.Success)
			mv = fmt.Sprintf("%.1f", e.Moves)
			rw = fmt.Sprintf("%.1f", e.Reward)
			if r.done {
				if cv := train.Converged(r.v.evals, m.cfg.Mode == "choose"); cv >= 0 {
					conv = fmt.Sprintf("ep %d", cv)
				} else {
					conv = "no"
				}
			}
			if bfs > 0 && e.Success == 1 {
				vsb = fmt.Sprintf("%+.0f moves", e.Moves-float64(bfs))
				isBest = "no"
				if e.Reward >= best-1e-9 {
					isBest = "yes ✓"
				}
			}
		}
		prog := fmt.Sprintf("%d%%", 100*r.v.ep/max(1, r.v.total))
		line := fmt.Sprintf("%-16s %9s %9s %10s %9s %12s %10s %10s %8s", r.name, prog, succ, mv, rw, conv, vsb, isBest, r.v.elapsed.Round(10*time.Millisecond))
		lines = append(lines, lipgloss.NewStyle().Foreground(c).Render("━ ")+line)
	}
	epsTxt := "epsilon " + m.cfg.Eps
	if bfs > 0 {
		epsTxt += fmt.Sprintf(" (best reward from value iteration: %.0f)", best)
	}
	note := sMuted.Render(fmt.Sprintf("Same board (%s), same seed (%d), %s, %d episodes each. ", m.b.Name, m.cfg.Seed, epsTxt, m.cfg.Episodes))
	if m.cmpKind == "qs" {
		note += sMuted.Render("Q-Learning learns the best greedy path. SARSA learns the value of what it really does (with exploring), so it may keep away from snakes.")
	}
	return lipgloss.JoinVertical(lipgloss.Left, top, "", bot, "", panel("Results (greedy test at the end)", strings.Join(lines, "\n")+"\n\n"+wrap(note, w-6), w))
}

// ---------- policy screen ----------

func (m model) viewPolicy() string {
	if m.agent == nil || m.agentKey != m.cfg.key() {
		return "\n" + panel("Policy view", "No trained agent for these settings.\nPress "+sKey.Render("t")+" to train one (fast), then come back.", 60)
	}
	e := m.agentEnv
	b := e.Board()
	ov := computeOverlay(m.cfg, e, m.agent, m.feat)
	bd := renderBoard(b, marks{agent: m.cursor}, ov, m.compact())
	sw := m.sideWidth()
	var info []string
	info = append(info, kv("Square", m.cursor))
	s, isSingle := e.(*env.Single)
	if isSingle && s.Config().Mode == env.Choose && b.Dest(m.cursor) == m.cursor && m.cursor < b.N {
		var q []float64
		if t, ok := m.agent.(rl.Tabular); ok {
			q = t.QTable()[m.cursor]
		} else {
			f := make([]float64, s.FeatureDim())
			if s.Config().Feat == env.FeatOneHot {
				f[m.cursor] = 1
			} else {
				env.LookFeatures(b, m.cursor, f)
			}
			q = m.agent.(interface{ QValues([]float64) []float64 }).QValues(f)
		}
		vi := plan.ValueIteration(s, m.cfg.Gamma)
		lo, hi := q[0], q[0]
		for _, x := range q {
			lo, hi = min(lo, x), max(hi, x)
		}
		best := argmax(q)
		for a, x := range q {
			to, ev := env.Move(b, m.cursor, a+1, false)
			mark := "  "
			if a == best {
				mark = sAgent.Render("▸ ")
			}
			frac := 0.0
			if hi > lo {
				frac = (x - lo) / (hi - lo)
			}
			info = append(info, fmt.Sprintf("%sdice %d→%3d %-7s %s %6.1f", mark, a+1, to, ev, bar(frac, 8, cAccent), x))
		}
		dist := b.Distances()
		info = append(info, "",
			kv("Agent picks", fmt.Sprintf("dice %d", best+1)),
			kv("BFS picks", fmt.Sprintf("dice %d", b.BFSAction(m.cursor, dist))),
			kv("VI picks", fmt.Sprintf("dice %d (best value %.1f)", vi.Policy[m.cursor]+1, vi.V[m.cursor])))
		// How often does the agent agree with the best policy?
		same, total := 0, 0
		for p := 1; p < b.N; p++ {
			if b.Dest(p) != p || !ov.ok[p] {
				continue
			}
			total++
			if fmt.Sprintf("→%d", vi.Policy[p]+1) == ov.label[p] {
				same++
			}
		}
		info = append(info, "", sMuted.Render(fmt.Sprintf("The agent picks the same dice as the best policy on %d of %d squares.", same, total)),
			sMuted.Render("Squares that the agent never visits may differ: it does not need them."))
	} else {
		info = append(info, sMuted.Render("Move the cursor to a normal square to see its Q values."),
			sMuted.Render("In random dice modes the label shows how many rolls (of 6)"),
			sMuted.Render("make the agent pass (P) or use the shield (S)."))
	}
	side := lipgloss.JoinVertical(lipgloss.Left, panel("Q values", strings.Join(info, "\n"), sw), heatLegend())
	return sideBySide(2, bd, side)
}

// ---------- settings screen ----------

func (m model) viewSettings() string {
	var lines []string
	for i, s := range settings {
		val := s.get(m.cfg)
		row := fmt.Sprintf("%-12s ◀ %-14s ▶", s.name, val)
		if i == m.setIdx {
			lines = append(lines, sSel.Render(" "+row+" ")+"  "+sMuted.Render(s.help))
		} else {
			lines = append(lines, " "+sHeading.Render(row))
		}
	}
	extra := sMuted.Render("Mode now: " + modeText[m.cfg.Mode])
	if m.cfg.Algo == "dqn" && !m.cfg.dqnOK() {
		extra += "\n" + sGold.Render("DQN works only with the modes choose and dynamic. Q-Learning will be used.")
	}
	return "\n" + panel("Settings", strings.Join(lines, "\n")+"\n\n"+extra, 0) + "\n\n" + renderBoard(m.b, marks{agent: 1}, nil, true)
}
