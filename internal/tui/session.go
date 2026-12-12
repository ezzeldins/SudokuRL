package tui

import (
	"fmt"
	"math"
	"sync"
	"sync/atomic"
	"time"

	"github.com/ezzeldins/SudokuRL/internal/board"
	"github.com/ezzeldins/SudokuRL/internal/env"
	"github.com/ezzeldins/SudokuRL/internal/experiment"
	"github.com/ezzeldins/SudokuRL/internal/rl"
	"github.com/ezzeldins/SudokuRL/internal/rl/dqn"
	"github.com/ezzeldins/SudokuRL/internal/train"
)

// Game modes in the app.
var modeNames = []string{"choose", "random+pass", "random", "random+shield", "dynamic", "versus"}

var modeText = map[string]string{
	"choose":        "agent picks the dice",
	"random+pass":   "random dice + pass",
	"random":        "random dice, no choice",
	"random+shield": "random dice + 1 shield",
	"dynamic":       "new board every game",
	"versus":        "2 players, capture",
}

// config is what the user picks in Settings.
type config struct {
	Board    string
	Mode     string
	Algo     string
	Episodes int
	Alpha    float64
	Gamma    float64
	Eps      string // decay, 0.1, 0.25
	Reward   string
	Opp      string
	Seed     uint64
}

func defaultConfig(boardName string) config {
	return config{Board: boardName, Mode: "choose", Algo: "qlearning", Episodes: 3000,
		Alpha: 0.1, Gamma: 0.99, Eps: "decay", Reward: "spec", Opp: "greedy", Seed: 1}
}

func (c config) key() string { return fmt.Sprintf("%+v", c) }

func (c config) board() *board.Board {
	switch c.Board {
	case "G200":
		return experiment.BigBoard(200)
	case "TRAP200":
		return experiment.TrapBoard()
	}
	b, err := board.Get(c.Board)
	if err != nil {
		b, _ = board.Preset("B50")
	}
	return b
}

func (c config) rewards() env.Rewards { return env.RewardsByName(c.Reward, c.Gamma) }

func (c config) opp() env.OppKind {
	for _, o := range env.OppKinds {
		if o.String() == c.Opp {
			return o
		}
	}
	return env.OppGreedy
}

// dqnOK says if DQN works in this mode.
func (c config) dqnOK() bool { return c.Mode == "choose" || c.Mode == "dynamic" }

// newEnv makes the game for the chosen mode.
func (c config) newEnv(b *board.Board, seed uint64) env.Env {
	r := c.rewards()
	switch c.Mode {
	case "random+pass":
		return env.NewSingle(b, env.Config{Mode: env.Random, AllowPass: true, Rewards: r}, seed)
	case "random":
		return env.NewSingle(b, env.Config{Mode: env.Random, Rewards: r}, seed)
	case "random+shield":
		return env.NewSingle(b, env.Config{Mode: env.Random, Shield: true, Rewards: r}, seed)
	case "dynamic":
		opt := board.Options{N: b.N, Snakes: len(b.Snakes()), Ladders: len(b.Ladders())}
		return env.NewDynamic(b.N, env.ObsLocal, r, env.NewBoardStream(opt, seed*7919, 1))
	case "versus":
		return env.NewVersus(b, c.opp(), r, seed)
	}
	return env.NewSingle(b, env.Config{Mode: env.Choose, Rewards: r}, seed)
}

func (c config) schedule() rl.Schedule {
	switch c.Eps {
	case "0.1":
		return rl.Constant(0.1)
	case "0.25":
		return rl.Constant(0.25)
	}
	return rl.ExpDecay(1, 0.01, 0.6)
}

func (c config) newLearner(algo string, e env.Env) (rl.Learner, bool) {
	p := rl.Params{Alpha: c.Alpha, Gamma: c.Gamma, Epsilon: 1, Seed: c.Seed*1000 + 1}
	dc := dqn.DefaultConfig()
	l, feat, err := experiment.NewLearner(algo, e, p, &dc)
	if err != nil {
		l, _ = rl.NewTabular("qlearning", e.NumStates(), e.NumActions(), p)
		feat = false
	}
	return l, feat
}

// ---------- training session ----------

// speeds are episodes per second. 0 means "watch every step".
var speeds = []int{0, 5, 25, 150, 1000, -1}
var speedNames = []string{"watch steps", "5 ep/s", "25 ep/s", "150 ep/s", "1000 ep/s", "max"}

// session trains one agent in the background.
type session struct {
	cfg   config
	algo  string
	b     *board.Board
	e     env.Env
	l     rl.Learner
	feat  bool
	total int

	paused atomic.Bool
	stop   atomic.Bool
	speed  atomic.Int32

	mu      sync.Mutex
	ep      int
	done    bool
	rewards []float64
	moves   []float64
	success []float64
	evals   []train.EvalStat
	eps     float64
	livePos int
	liveOpp int
	curB    *board.Board
	ov      *overlay
	started time.Time
	elapsed time.Duration
}

func newSession(c config, algo string, speed int) *session {
	b := c.board()
	e := c.newEnv(b, c.Seed*7+3)
	l, feat := c.newLearner(algo, e)
	s := &session{cfg: c, algo: algo, b: b, e: e, l: l, feat: feat, total: c.Episodes, started: time.Now(), curB: e.Board()}
	s.speed.Store(int32(speed))
	return s
}

func (s *session) start() { go s.run() }

func (s *session) run() {
	sched := s.cfg.schedule()
	maxSteps := 10 * s.b.N
	evalEvery := max(5, s.total/100)
	evalEnv := func() env.Env { return s.cfg.newEnv(s.b, 424242) }
	evalRuns := 1
	if s.cfg.Mode != "choose" {
		evalRuns = 100
	}
	lastOv := time.Time{}
	for ep := 0; ep < s.total; ep++ {
		for s.paused.Load() && !s.stop.Load() {
			time.Sleep(30 * time.Millisecond)
		}
		if s.stop.Load() {
			break
		}
		t0 := time.Now()
		s.l.SetEpsilon(sched(ep, s.total))
		watch := speeds[s.speed.Load()] == 0
		o := train.Obs(s.e, s.e.Reset(), s.feat)
		a := s.l.Start(o)
		total, moves, won, done := 0.0, 0, false, false
		for t := 0; t < maxSteps; t++ {
			st := s.e.Step(a)
			total += st.Reward
			moves++
			o2 := train.Obs(s.e, st.State, s.feat)
			a = s.l.Observe(o, a, st.Reward, o2, st.Done)
			o = o2
			if watch {
				s.mu.Lock()
				s.livePos = s.e.Pos()
				s.curB = s.e.Board()
				if v, ok := s.e.(*env.Versus); ok {
					s.liveOpp = v.OppPos()
				}
				s.mu.Unlock()
				time.Sleep(60 * time.Millisecond)
				if s.stop.Load() {
					break
				}
			}
			if st.Done {
				won, done = st.Won, true
				break
			}
		}
		s.l.End(!done, o)
		var ev *train.EvalStat
		if (ep+1)%evalEvery == 0 || ep == s.total-1 {
			e := train.Evaluate(evalEnv(), s.l, evalRuns, maxSteps, s.feat)
			e.Episode = ep + 1
			ev = &e
		}
		var ov *overlay
		if time.Since(lastOv) > 150*time.Millisecond || ep == s.total-1 {
			ov = computeOverlay(s.cfg, s.e, s.l, s.feat)
			lastOv = time.Now()
		}
		s.mu.Lock()
		s.ep = ep + 1
		s.rewards = append(s.rewards, total)
		s.moves = append(s.moves, float64(moves))
		s.success = append(s.success, b2f(won))
		s.eps = s.l.Epsilon()
		s.livePos = s.e.Pos()
		s.curB = s.e.Board()
		if v, ok := s.e.(*env.Versus); ok {
			s.liveOpp = v.OppPos()
		}
		if ev != nil {
			s.evals = append(s.evals, *ev)
		}
		if ov != nil {
			s.ov = ov
		}
		s.elapsed = time.Since(s.started)
		s.mu.Unlock()
		if sp := speeds[s.speed.Load()]; sp > 0 {
			if wait := time.Second/time.Duration(sp) - time.Since(t0); wait > 0 {
				time.Sleep(wait)
			}
		}
	}
	s.mu.Lock()
	s.done = true
	s.ov = computeOverlay(s.cfg, s.e, s.l, s.feat)
	s.elapsed = time.Since(s.started)
	s.mu.Unlock()
}

// view is a copy of the session state, safe to read in the UI.
type view struct {
	ep, total            int
	done                 bool
	rewards, moves, succ []float64
	evals                []train.EvalStat
	eps                  float64
	pos, opp             int
	b                    *board.Board
	ov                   *overlay
	elapsed              time.Duration
}

func (s *session) snapshot() view {
	s.mu.Lock()
	defer s.mu.Unlock()
	return view{ep: s.ep, total: s.total, done: s.done,
		rewards: append([]float64(nil), s.rewards...), moves: append([]float64(nil), s.moves...),
		succ: append([]float64(nil), s.success...), evals: append([]train.EvalStat(nil), s.evals...),
		eps: s.eps, pos: s.livePos, opp: s.liveOpp, b: s.curB, ov: s.ov, elapsed: s.elapsed}
}

func b2f(b bool) float64 {
	if b {
		return 1
	}
	return 0
}

// ---------- policy overlay ----------

// computeOverlay asks the agent what it would do on each square.
// For the table agents we read the Q table. For the DQN we run the network.
func computeOverlay(c config, e env.Env, l rl.Learner, feat bool) *overlay {
	b := e.Board()
	ov := newOverlay(b.N)
	tab, isTab := l.(rl.Tabular)
	qOf := func(s int, f []float64) []float64 {
		if isTab {
			return tab.QTable()[s]
		}
		if d, ok := l.(*dqn.DQN); ok && f != nil {
			return d.QValues(f)
		}
		return nil
	}
	f := make([]float64, env.LookDim)
	for pos := 1; pos < b.N; pos++ {
		if b.Dest(pos) != pos {
			continue // the agent never stands on a jump start
		}
		switch x := e.(type) {
		case *env.Single:
			if x.Config().Mode == env.Choose {
				var feats []float64
				if feat {
					feats = make([]float64, x.FeatureDim())
					if x.Config().Feat == env.FeatOneHot {
						feats[pos] = 1
					} else {
						env.LookFeatures(b, pos, feats)
					}
				}
				q := qOf(pos, feats)
				if q == nil {
					continue
				}
				a := argmax(q)
				ov.label[pos], ov.value[pos], ov.ok[pos] = fmt.Sprintf("→%d", a+1), q[a], true
				continue
			}
			// Random dice: count the special choices over the 6 rolls.
			sh := 0
			if x.Config().Shield {
				sh = 1
			}
			special, sum := 0, 0.0
			for roll := 1; roll <= 6; roll++ {
				q := qOf(x.Encode(pos, roll, sh), nil)
				if q == nil {
					continue
				}
				a := argmax(q)
				sum += q[a]
				if a > 0 && (x.Config().AllowPass || pos+roll <= b.N && b.IsSnake(pos+roll)) {
					special++
				}
			}
			ov.value[pos], ov.ok[pos] = sum/6, true
			if special > 0 {
				if x.Config().Shield && !x.Config().AllowPass {
					ov.label[pos] = fmt.Sprintf("S:%d", special)
				} else {
					ov.label[pos] = fmt.Sprintf("P:%d", special)
				}
			}
		case *env.Versus:
			q := qOf(pos*(b.N+1)+x.OppPos(), nil)
			if q != nil {
				a := argmax(q)
				ov.label[pos], ov.value[pos], ov.ok[pos] = fmt.Sprintf("→%d", a+1), q[a], true
			}
		case *env.Dynamic:
			var q []float64
			if feat {
				env.LookFeatures(b, pos, f)
				q = qOf(0, f)
			} else if x.Obs == env.ObsLocal {
				q = qOf(env.LocalCode(b, pos), nil)
			} else {
				q = qOf(pos, nil)
			}
			if q != nil {
				a := argmax(q)
				ov.label[pos], ov.value[pos], ov.ok[pos] = fmt.Sprintf("→%d", a+1), q[a], true
			}
		}
	}
	// Clip extreme values so the colors show the shape.
	for s := range ov.value {
		if math.IsNaN(ov.value[s]) || math.IsInf(ov.value[s], 0) {
			ov.ok[s] = false
		}
	}
	return ov
}

func argmax(q []float64) int {
	b := 0
	for i := range q {
		if q[i] > q[b] {
			b = i
		}
	}
	return b
}
