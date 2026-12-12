package tui

import (
	"fmt"
	"time"
)

// Dump draws one screen as text and gives it back. It is for tests
// and for pictures in the README. Training runs to the end first.
func Dump(screen, boardName, mode, algo string, w, h int) (string, error) {
	m := newModel(boardName, mode, algo)
	m.w, m.h = w, h
	switch screen {
	case "menu":
		m.scr = scrMenu
	case "settings":
		m.scr = scrSettings
	case "board":
		m.scr = scrBoard
	case "demo":
		m.demo = 1
		m.scr = scrBoard
	case "play", "play-trained":
		if screen == "play-trained" {
			s := newSession(m.cfg, m.cfg.Algo, len(speeds)-1)
			s.run()
			m.sess = s
			m.onTick()
			m.startGame(polTrained)
		} else {
			m.startGame(polRandom)
		}
		for i := 0; i < 6; i++ {
			m.g.step()
		}
		m.scr = scrPlay
	case "train", "policy":
		s := newSession(m.cfg, m.cfg.Algo, len(speeds)-1)
		s.run()
		m.sess = s
		m.onTick()
		m.scr = scrTrain
		if screen == "policy" {
			m.scr = scrPolicy
			m.cursor = 2
		}
	case "compare":
		m.startCompare("qs")
		for _, s := range m.cmp {
			for !s.snapshot().done {
				time.Sleep(20 * time.Millisecond)
			}
		}
		m.scr = scrCompare
	default:
		return "", fmt.Errorf("unknown screen %q (menu, settings, board, demo, play, play-trained, train, policy, compare)", screen)
	}
	return m.View(), nil
}
