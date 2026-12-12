# Short commands for this project. Use "make help" to see them.

PY := .venv/bin/python
BIN := bin/dicerl

.PHONY: help build test tui experiments quick plots venv all clean

help:
	@echo "make build        build the program into bin/dicerl"
	@echo "make test         run go vet and all Go tests"
	@echo "make tui          open the terminal app (TUI)"
	@echo "make experiments  run all experiments for the report (about 5 min)"
	@echo "make quick        run all tests fast, with small numbers"
	@echo "make plots        make the figures from results/"
	@echo "make all          experiments + plots"

build:
	go build -o $(BIN) ./cmd/dicerl

test:
	go vet ./...
	go test ./...

tui: build
	./$(BIN) tui

experiments: build
	./$(BIN) experiment -suite all -out results

quick: build
	./$(BIN) experiment -suite all -out results -quick

$(PY):
	python3 -m venv .venv
	$(PY) -m pip install -q -r plots/requirements.txt

venv: $(PY)

plots: $(PY)
	$(PY) plots/plot.py results figures

all: experiments plots

clean:
	rm -rf bin
