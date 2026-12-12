// Command dicerl is the Smart Dice Board Game.
//
//	dicerl                 open the terminal app (TUI)
//	dicerl board B100      show a board, its BFS path and its loops
//	dicerl experiment      run all experiments and write results/
//	dicerl train ...       train one agent and print the result
package main

import (
	"flag"
	"fmt"
	"os"
	"strings"

	"github.com/ezzeldins/SudokuRL/internal/board"
	"github.com/ezzeldins/SudokuRL/internal/env"
	"github.com/ezzeldins/SudokuRL/internal/experiment"
	"github.com/ezzeldins/SudokuRL/internal/plan"
	"github.com/ezzeldins/SudokuRL/internal/rl"
	"github.com/ezzeldins/SudokuRL/internal/train"
	"github.com/ezzeldins/SudokuRL/internal/tui"
)

func main() {
	args := os.Args[1:]
	cmd := "tui"
	if len(args) > 0 && !strings.HasPrefix(args[0], "-") {
		cmd, args = args[0], args[1:]
	}
	var err error
	switch cmd {
	case "tui":
		err = runTUI(args)
	case "board":
		err = runBoard(args)
	case "experiment":
		err = runExperiment(args)
	case "train":
		err = runTrain(args)
	case "help", "-h", "--help":
		usage()
	default:
		fmt.Fprintf(os.Stderr, "unknown command %q\n\n", cmd)
		usage()
		os.Exit(2)
	}
	if err != nil {
		fmt.Fprintln(os.Stderr, "error:", err)
		os.Exit(1)
	}
}

func usage() {
	fmt.Println(`dicerl - Smart Dice Board Game with Reinforcement Learning

Commands:
  dicerl [tui] [-board B50] [-mode choose] [-algo qlearning]
                                open the terminal app
  dicerl board [B30|B50|B100]   show a board and its BFS path
  dicerl experiment [-suite all] [-out results] [-quick]
                                run the experiments
  dicerl train -board B50 -algo qlearning -episodes 3000
                                train one agent and print the result`)
}

func runTUI(args []string) error {
	fs := flag.NewFlagSet("tui", flag.ExitOnError)
	dump := fs.String("dump", "", "print one screen and stop (menu, board, play, train, compare, policy)")
	b := fs.String("board", "B50", "board name or JSON file")
	mode := fs.String("mode", "", "game mode: choose, random+pass, random, random+shield, dynamic, versus")
	algo := fs.String("algo", "", "algorithm: qlearning, sarsa, expsarsa, mc, doubleq, dqn")
	w := fs.Int("width", 140, "width for -dump")
	h := fs.Int("height", 45, "height for -dump")
	fs.Parse(args)
	if *dump != "" {
		out, err := tui.Dump(*dump, *b, *mode, *algo, *w, *h)
		if err != nil {
			return err
		}
		fmt.Println(out)
		return nil
	}
	return tui.Run(*b, *mode, *algo)
}

func runBoard(args []string) error {
	name := "B100"
	if len(args) > 0 {
		name = args[0]
	}
	b, err := board.Get(name)
	if err != nil {
		return err
	}
	fmt.Println(b)
	fmt.Print("Ladders:")
	for _, l := range b.Ladders() {
		fmt.Printf(" %d->%d", l.From, l.To)
	}
	fmt.Print("\nSnakes: ")
	for _, s := range b.Snakes() {
		fmt.Printf(" %d->%d", s.From, s.To)
	}
	path := b.ShortestPath()
	fmt.Printf("\nBFS shortest path: %d moves\n", len(path))
	for _, e := range path {
		fmt.Printf("  %3d --dice %d--> %3d\n", e.From, e.Dice, e.To)
	}
	for _, lp := range b.FindLoops() {
		fmt.Printf("Loop: ladder %d->%d inside snake %d->%d\n", lp.Ladder.From, lp.Ladder.To, lp.Snake.From, lp.Snake.To)
	}
	// Best policy for the spec rewards (value iteration).
	e := env.NewSingle(b, env.Config{Mode: env.Choose, Rewards: env.SpecRewards()}, 1)
	if loop := plan.PositiveCycle(e); loop != nil {
		fmt.Printf("Warning: with the spec rewards there is a loop with positive reward: %v\n", loop)
	} else {
		fmt.Println("With the spec rewards there is no loop with positive reward.")
	}
	vi := plan.ValueIteration(e, 0.99)
	st, steps := train.Play(e, func(o rl.Obs) int { return vi.Policy[o.S] }, 10*b.N, false, nil)
	fmt.Printf("Value iteration (spec rewards): %d moves, reward %.0f\n", st.Moves, st.Reward)
	for _, s := range steps {
		fmt.Printf("  %3d --dice %d--> %3d  %-7s %+.0f\n", s.Info.From, s.Info.Dice, s.Info.To, s.Info.Event, s.Reward)
	}
	return nil
}

func runTrain(args []string) error {
	fs := flag.NewFlagSet("train", flag.ExitOnError)
	bname := fs.String("board", "B50", "board name or JSON file")
	algo := fs.String("algo", "qlearning", "qlearning, sarsa, expsarsa, mc, doubleq, dqn, random")
	eps := fs.Int("episodes", 3000, "training episodes")
	mode := fs.String("mode", "choose", "choose or random")
	pass := fs.Bool("pass", true, "random mode: the agent may pass")
	shield := fs.Bool("shield", false, "random mode: one shield")
	rw := fs.String("reward", "spec", strings.Join(env.RewardNames, ", "))
	seed := fs.Uint64("seed", 1, "seed")
	fs.Parse(args)
	b, err := board.Get(*bname)
	if err != nil {
		return err
	}
	spec := experiment.RunSpec{
		Board: b, Algo: *algo, Episodes: *eps, Seed: *seed,
		Mode: *mode, Pass: *pass, Shield: *shield, Reward: *rw,
	}
	res, err := experiment.TrainOne(spec)
	if err != nil {
		return err
	}
	fmt.Printf("%s on %s: success %.0f%%, moves %.1f, reward %.1f, converged at %d, %.2fs\n",
		res.Algo, b.Name, 100*res.Final.Success, res.Final.Moves, res.Final.Reward, res.ConvergedAt, res.Seconds)
	fmt.Printf("BFS shortest path: %d moves\n", b.Distances()[1])
	return nil
}

func runExperiment(args []string) error {
	fs := flag.NewFlagSet("experiment", flag.ExitOnError)
	suite := fs.String("suite", "all", "all or a list: "+strings.Join(experiment.SuiteNames, ","))
	out := fs.String("out", "results", "output folder")
	quick := fs.Bool("quick", false, "fewer seeds and episodes (for a fast check)")
	fs.Parse(args)
	return experiment.RunSuites(*suite, *out, *quick)
}
