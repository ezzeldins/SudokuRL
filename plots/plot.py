"""Make the figures for the report from the files in results/.

Use:  .venv/bin/python plots/plot.py [results_dir] [figures_dir]

The Go program (dicerl experiment) makes the data. This file only draws it.
"""
import json
import os
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.patches import FancyArrowPatch, Rectangle  # noqa: E402
from matplotlib.ticker import FuncFormatter, LogLocator, MaxNLocator, NullFormatter  # noqa: E402

RES = sys.argv[1] if len(sys.argv) > 1 else "results"
OUT = sys.argv[2] if len(sys.argv) > 2 else "figures"
os.makedirs(OUT, exist_ok=True)

# ---------- style (light mode, hairline grid, thin lines) ----------
INK, INK2, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
SLOTS = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
GRAY, DARK = "#9c9c9c", "#666666"

# One color per algorithm, the same in every figure.
COLOR = {
    "Q-Learning": SLOTS[0], "SARSA": SLOTS[1], "Expected SARSA": SLOTS[2],
    "Monte Carlo": SLOTS[3], "Double Q": SLOTS[4], "DQN": SLOTS[5],
    "DQN (one-hot)": SLOTS[6], "Random": GRAY, "TD(0)": SLOTS[0],
}
ALGOS = ["Q-Learning", "SARSA", "Expected SARSA", "Monte Carlo", "Double Q"]
BOARDS = ["B30", "B50", "B100"]

plt.rcParams.update({
    "figure.dpi": 150, "savefig.dpi": 150, "savefig.bbox": "tight",
    "font.family": "sans-serif", "font.size": 9,
    "axes.edgecolor": AXIS, "axes.linewidth": 0.8, "axes.labelcolor": INK2,
    "axes.titlesize": 10, "axes.titleweight": "bold", "axes.titlecolor": INK,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "grid.linestyle": "-",
    "xtick.color": INK2, "ytick.color": INK2, "xtick.major.size": 0, "ytick.major.size": 0,
    "lines.linewidth": 1.6, "legend.frameon": False, "legend.fontsize": 8,
})


def load_curves(suite):
    path = os.path.join(RES, f"{suite}_curves.csv")
    return pd.read_csv(path) if os.path.exists(path) else pd.DataFrame()


SUMMARY = json.load(open(os.path.join(RES, "summary.json")))


def rows(suite):
    return pd.DataFrame(SUMMARY.get(suite, []))


def save(fig, name):
    fig.savefig(os.path.join(OUT, name), facecolor="white")
    plt.close(fig)
    print("wrote", name)


def band(ax, x, y, sd, color, label, alpha=0.15, lw=2):
    ax.plot(x, y, color=color, lw=lw, label=label)
    if sd is not None:
        ax.fill_between(x, y - sd, y + sd, color=color, alpha=alpha, lw=0)


def ref_line(ax, y, text, color=DARK, below=False):
    """A thin solid reference line with a label (for BFS or best values).
    below=True puts the label under the line (use it when the curves come from above)."""
    ax.axhline(y, color=color, lw=1, zorder=1)
    ax.annotate(text, xy=(1, y), xycoords=("axes fraction", "data"), xytext=(-2, -3 if below else 3),
                textcoords="offset points", ha="right", va="top" if below else "bottom", fontsize=7.5, color=INK2)


def plain_log(ax, axis="y", subs=(1, 2, 5)):
    """Log scale with plain numbers (5, 10, 20, 50) and not 2x10^1."""
    a = ax.yaxis if axis == "y" else ax.xaxis
    (ax.set_yscale if axis == "y" else ax.set_xscale)("log")
    a.set_major_locator(LogLocator(base=10, subs=subs))
    a.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
    a.set_minor_formatter(NullFormatter())


def legend_top(fig, ax_list, ncol=6, y=1.06):
    handles, labels = [], []
    for ax in ax_list:
        for h, l in zip(*ax.get_legend_handles_labels()):
            if l not in labels:
                handles.append(h)
                labels.append(l)
    fig.legend(handles, labels, loc="upper center", ncol=ncol, bbox_to_anchor=(0.5, y))


def smooth(y, k):
    if k <= 1:
        return np.asarray(y)
    return pd.Series(y).rolling(k, min_periods=1).mean().to_numpy()


def best_return(board):
    r = rows("core")
    v = r[(r.board == board) & (r.algo == "Value Iteration (best return)")]
    return float(v.reward.iloc[0]) if len(v) else None


def bfs_moves(board):
    r = rows("core")
    v = r[(r.board == board) & (r.algo == "BFS (shortest path)")]
    return float(v.moves.iloc[0]) if len(v) else None


# ---------- core: reward, moves, success ----------
def core_curves():
    df = load_curves("core")
    if df.empty:
        return
    tr = df[df.kind == "train"]
    for metric, ylabel, fname in [("reward", "Total reward per episode", "core_reward.png"),
                                  ("moves", "Moves per episode", "core_moves.png")]:
        fig, axes = plt.subplots(1, 3, figsize=(12, 3.4))
        for ax, b in zip(axes, BOARDS):
            d = tr[tr.board == b]
            for algo in ["Random"] + ALGOS:
                a = d[d.algo == algo]
                if len(a):
                    band(ax, a.episode, a[metric], a[metric + "_sd"], COLOR[algo], algo)
            if metric == "reward" and best_return(b) is not None:
                ref_line(ax, best_return(b), f"best possible {best_return(b):.0f}")
            if metric == "moves" and bfs_moves(b) is not None:
                ref_line(ax, bfs_moves(b), f"BFS shortest {bfs_moves(b):.0f} moves", below=True)
                plain_log(ax)
            ax.set_title(b)
            ax.set_xlabel("Training episode")
        axes[0].set_ylabel(ylabel)
        legend_top(fig, axes)
        fig.suptitle("Mean of 10 seeds, band = 1 standard deviation (with exploring, epsilon goes from 1 to 0.01)",
                     y=-0.02, fontsize=8, color=INK2)
        save(fig, fname)

    # Success: in choose mode every game reaches the goal (100%), so we show
    # the part of seeds whose greedy policy plays the best game.
    op = df[df.kind == "optimal"]
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.2), sharey=True)
    for ax, b in zip(axes, BOARDS):
        d = op[op.board == b]
        for algo in ALGOS:
            a = d[d.algo == algo]
            ax.plot(a.episode, a.success, color=COLOR[algo], label=algo)
        ax.set_xscale("log")
        ax.set_title(b)
        ax.set_xlabel("Training episode (log scale)")
        ax.set_ylim(-0.03, 1.05)
    axes[0].set_ylabel("Success rate\n(part of seeds with the best game)")
    legend_top(fig, axes, ncol=5)
    fig.suptitle("Greedy test every 5 episodes. At the end every agent reaches the goal in 100% of games, "
                 "so here success = the greedy game is the best possible one.",
                 y=-0.03, fontsize=8, color=INK2)
    save(fig, "core_success.png")


def convergence():
    r = rows("core")
    if r.empty:
        return
    fig, axes = plt.subplots(1, 3, figsize=(12, 2.8), sharey=True)
    for ax, b in zip(axes, BOARDS):
        d = r[(r.board == b) & r.algo.isin(ALGOS)].set_index("algo").reindex(ALGOS)
        y = np.arange(len(ALGOS))[::-1]
        for yi, algo in zip(y, ALGOS):
            m, sd = d.loc[algo, "conv"], d.loc[algo, "conv_sd"]
            lo = max(1, m - sd)
            ax.plot([lo, m + sd], [yi, yi], color=COLOR[algo], lw=2, alpha=0.5)
            ax.plot(m, yi, "o", ms=8, color=COLOR[algo], mec="white", mew=2)
            ax.annotate(f"{m:.0f}", (m, yi), xytext=(0, 7), textcoords="offset points", ha="center", fontsize=7.5, color=INK)
        ax.set_yticks(y)
        ax.set_yticklabels(ALGOS)
        ax.set_xscale("log")
        ax.set_title(b)
        ax.set_xlabel("Episode of convergence (log scale)")
        ax.grid(axis="y", visible=False)
    fig.suptitle("Mean ± 1 SD over 10 seeds. Convergence = the greedy test stays within 1% of its final value.",
                 y=-0.05, fontsize=8, color=INK2)
    save(fig, "convergence.png")


def q_vs_sarsa():
    df = load_curves("qvs")
    if df.empty:
        return
    tr = df[df.kind == "train"]
    fig, axes = plt.subplots(2, 3, figsize=(12, 5.6))
    for i, eps in enumerate(["eps=0.10", "eps=0.25"]):
        for j, b in enumerate(BOARDS):
            ax = axes[i, j]
            d = tr[(tr.board == b) & (tr.variant == eps)]
            for algo in ["Q-Learning", "SARSA", "Expected SARSA"]:
                a = d[d.algo == algo]
                band(ax, a.episode, smooth(a.reward, 5), smooth(a.reward_sd, 5), COLOR[algo], algo, alpha=0.1)
            if best_return(b):
                ref_line(ax, best_return(b), f"best possible {best_return(b):.0f}")
            lo = d.reward.quantile(0.05) if len(d) else 0
            ax.set_ylim(lo - 5, best_return(b) + 5 if best_return(b) else None)
            ax.set_title(f"{b}, constant epsilon {eps[4:]}")
            if i == 1:
                ax.set_xlabel("Training episode")
        axes[i, 0].set_ylabel("Reward per episode\n(with exploring)")
    legend_top(fig, axes.flatten(), ncol=3)
    save(fig, "q_vs_sarsa.png")

    # Core comparison: greedy test moves for Q-Learning vs SARSA.
    core = load_curves("core")
    ev = core[core.kind == "eval"]
    fig, axes = plt.subplots(1, 3, figsize=(12, 3))
    for ax, b in zip(axes, BOARDS):
        for algo in ["Q-Learning", "SARSA"]:
            a = ev[(ev.board == b) & (ev.algo == algo)]
            band(ax, a.episode, a.moves, a.moves_sd, COLOR[algo], algo)
        r = rows("core")
        vi = r[(r.board == b) & (r.algo == "Value Iteration (best return)")]
        if len(vi):
            ref_line(ax, float(vi.moves.iloc[0]), f"best policy {float(vi.moves.iloc[0]):.0f} moves", below=True)
        ax.set_xscale("log")
        plain_log(ax)
        ax.set_title(b)
        ax.set_xlabel("Training episode (log scale)")
    axes[0].set_ylabel("Greedy test: moves")
    legend_top(fig, axes, ncol=2)
    save(fig, "q_vs_sarsa_greedy.png")


# ---------- Env B: random dice ----------
def stochastic():
    w = os.path.join(RES, "stoch_win_by_t.csv")
    if os.path.exists(w):
        df = pd.read_csv(w)
        fig, axes = plt.subplots(1, 3, figsize=(12, 3.2), sharey=True)
        styles = {"Pure chance": (GRAY, "Pure chance (always move)"), "Value Iteration": (DARK, "Value iteration (best reward)"),
                  "Q-Learning": (COLOR["Q-Learning"], "Q-Learning (learned)")}
        for ax, b in zip(axes, BOARDS):
            for pol, (c, lab) in styles.items():
                d = df[(df.board == b) & (df.policy == pol)]
                ax.plot(d.t, d.win_prob, color=c, label=lab, lw=2 if pol != "Value Iteration" else 1.4)
            ax.set_title(b)
            ax.set_xlabel("Move number")
            ax.set_xlim(0, {"B30": 60, "B50": 80, "B100": 140}[b])
        axes[0].set_ylabel("Chance to have reached\nthe goal (exact)")
        legend_top(fig, axes, ncol=3)
        save(fig, "stoch_win.png")
    t = os.path.join(RES, "stoch_td.csv")
    if os.path.exists(t):
        df = pd.read_csv(t)
        fig, axes = plt.subplots(1, 3, figsize=(12, 3), sharey=True)
        for ax, b in zip(axes, BOARDS):
            for algo in ["TD(0)", "Monte Carlo"]:
                d = df[(df.board == b) & (df.algo == algo)]
                band(ax, d.episode, d.rmse, d.rmse_sd, COLOR[algo], algo)
            ax.set_title(b)
            ax.set_xlabel("Episode")
            plain_log(ax)
        axes[0].set_ylabel("Error of V(s) vs exact\n(RMSE, log scale)")
        legend_top(fig, axes, ncol=2)
        save(fig, "stoch_td.png")
    r = rows("stoch")
    if not r.empty:
        fig, axes = plt.subplots(1, 3, figsize=(12, 2.9), sharey=True)
        order = ["Pure chance (always move)", "Value Iteration (best policy)"] + ALGOS
        for ax, b in zip(axes, BOARDS):
            d = r[r.board == b].set_index("algo")
            y = np.arange(len(order))[::-1]
            for yi, name in zip(y, order):
                if name not in d.index:
                    continue
                v = d.loc[name, "extra"]["exact_return"]
                c = COLOR.get(name, GRAY if name.startswith("Pure") else DARK)
                ax.plot(v, yi, "o", ms=8, color=c, mec="white", mew=2)
                ax.annotate(f"{v:.0f}", (v, yi), xytext=(8, -3), textcoords="offset points", fontsize=7.5, color=INK)
            ax.set_yticks(y)
            ax.set_yticklabels(["Pure chance", "Value iteration"] + ALGOS)
            ax.set_title(b)
            ax.set_xlabel("Expected total reward (exact)")
            ax.grid(axis="y", visible=False)
        save(fig, "stoch_return.png")


def shield():
    r = rows("shield")
    if r.empty:
        return
    fig, axes = plt.subplots(1, 2, figsize=(13, 4), gridspec_kw={"width_ratios": [1, 1.2]})
    ax = axes[0]
    names = ["No shield (pure chance)", "Rule: shield on first snake", "Value Iteration (best policy)", "Q-Learning", "SARSA"]
    labels = ["No shield", "Rule: first snake", "Value iteration", "Q-Learning", "SARSA"]
    colors = [GRAY, "#c2c2c2", DARK, COLOR["Q-Learning"], COLOR["SARSA"]]
    x = np.arange(len(BOARDS))
    wbar = 0.15
    for k, (n, lab, c) in enumerate(zip(names, labels, colors)):
        vals = []
        for b in BOARDS:
            d = r[(r.board == b) & (r.algo == n)]
            vals.append(d.extra.iloc[0]["exact_len"] if len(d) else np.nan)
        ax.bar(x + (k - 2) * (wbar + 0.01), vals, width=wbar, color=c, label=lab)
    ax.set_xticks(x)
    ax.set_xticklabels(BOARDS)
    ax.set_ylabel("Expected moves to the goal (exact)")
    ax.set_title("A shield makes the game shorter")
    ax.legend(ncol=2, loc="upper left")
    ax.grid(axis="x", visible=False)
    # Which snakes are blocked on B100?
    u = os.path.join(RES, "shield_use.csv")
    if os.path.exists(u):
        df = pd.read_csv(u)
        d = df[df.board == "B100"]
        snakes = d[["snake_from", "snake_len"]].drop_duplicates().sort_values("snake_len")
        ax = axes[1]
        y = np.arange(len(snakes))
        pols = [("Rule: first snake", "#c2c2c2", "Rule: first snake"),
                ("Value Iteration (fewest moves)", SLOTS[6], "Value iteration, goal = fewest moves"),
                ("Value Iteration", DARK, "Value iteration, goal = best reward"),
                ("Q-Learning", COLOR["Q-Learning"], "Q-Learning (learned)")]
        hb = 0.2
        for k, (p, c, lab) in enumerate(pols):
            vals = [d[(d.policy == p) & (d.snake_from == s)].times_blocked_per_game.sum() for s in snakes.snake_from]
            ax.barh(y + (k - 1.5) * (hb + 0.01), vals, height=hb, color=c, label=lab)
        ax.set_yticks(y)
        ax.set_yticklabels([f"{f} to {f - l} (length {l})" for f, l in zip(snakes.snake_from, snakes.snake_len)])
        ax.set_xlabel("Times the shield blocks this snake, per game")
        ax.set_title("B100: which snake gets the shield?")
        ax.legend(loc="upper center", bbox_to_anchor=(0.4, -0.16), ncol=2, fontsize=7.5)
        ax.grid(axis="y", visible=False)
    fig.subplots_adjust(wspace=0.45)
    save(fig, "shield.png")


# ---------- Env C: dynamic board ----------
DYN_COLOR = {
    "Q-Learning (sees square only)": GRAY,
    "Q-Learning (sees square only, board changes every 200 ep)": "#c2c2c2",
    "Q-Learning (sees next 6 squares)": COLOR["Q-Learning"],
    "DQN (sees next 6 squares + square)": COLOR["DQN"],
}
DYN_SHORT = {
    "BFS on each board (knows the board)": "BFS (knows each board)",
    "Rule: go furthest now": "Rule: go furthest now",
    "Q-Learning (sees square only)": "QL, sees square",
    "Q-Learning (sees square only, board changes every 200 ep)": "QL, sees square, new board / 200 ep",
    "Q-Learning (sees next 6 squares)": "QL, sees next 6 squares",
    "DQN (sees next 6 squares + square)": "DQN, sees next 6 + square",
    "Random policy": "Random policy",
}


def dynamic():
    df = load_curves("dynamic")
    r = rows("dynamic")
    if df.empty or r.empty:
        return
    fig, axes = plt.subplots(1, 2, figsize=(12, 3.4))
    ax = axes[0]
    ev = df[df.kind == "eval"]
    for name, c in DYN_COLOR.items():
        a = ev[ev.algo == name]
        band(ax, a.episode, a.success, a.success_sd, c, DYN_SHORT[name])
    ax.set_xscale("log")
    ax.set_xlabel("Training episode (log scale)")
    ax.set_ylabel("Success on 100 unseen boards")
    ax.set_title("Learning on a changing board")
    ax.legend(loc="lower left", fontsize=7)
    ax = axes[1]
    order = ["BFS on each board (knows the board)", "Rule: go furthest now"] + list(DYN_COLOR) + ["Random policy"]
    y = np.arange(len(order))[::-1]
    for yi, name in zip(y, order):
        d = r[r.algo == name]
        if not len(d):
            continue
        ratio = d.extra.iloc[0].get("moves_vs_bfs", np.nan)
        succ = d.success.iloc[0]
        c = DYN_COLOR.get(name, DARK if "BFS" in name or "Rule" in name else "#d4d4d4")
        ax.barh(yi, ratio, height=0.6, color=c)
        ax.annotate(f"{ratio:.2f}x  ({100 * succ:.0f}% win)", (ratio, yi), xytext=(4, -3), textcoords="offset points", fontsize=7.5, color=INK)
    ax.set_yticks(y)
    ax.set_yticklabels([DYN_SHORT[n] for n in order], fontsize=8)
    ax.set_xlabel("Moves / BFS moves (games that reached the goal)")
    ax.set_title("Unseen boards: how long is the game?")
    ax.set_xlim(0, max(7, ax.get_xlim()[1] * 1.15))
    ax.grid(axis="y", visible=False)
    fig.subplots_adjust(wspace=0.5)
    save(fig, "dynamic.png")

    ad = load_curves("adapt")
    if not ad.empty:
        fig, ax = plt.subplots(figsize=(6, 3.2))
        ev = ad[ad.kind == "eval"]
        for name, c in [("Warm start (old Q table from board A)", SLOTS[0]), ("From scratch (new Q table)", SLOTS[1])]:
            a = ev[ev.algo == name]
            band(ax, a.episode, a.moves, a.moves_sd, c, name)
        ar = rows("adapt")
        if len(ar):
            ref_line(ax, ar.extra.iloc[0]["bfs_moves"], f"BFS {ar.extra.iloc[0]['bfs_moves']:.0f} moves", below=True)
        plain_log(ax)
        ax.set_xscale("log")
        ax.set_xlabel("Episodes on the new board B (log scale)")
        ax.set_ylabel("Greedy test: moves")
        ax.set_title("The board changes: keep the old Q table or start again?")
        ax.legend(loc="upper right", fontsize=7.5)
        save(fig, "adapt.png")


# ---------- two players ----------
def versus():
    df = load_curves("versus")
    r = rows("versus")
    if df.empty:
        return
    fig, axes = plt.subplots(2, 3, figsize=(12, 5.8), sharey=True)
    for i, b in enumerate(["B50", "B100"]):
        for j, opp in enumerate(["random", "greedy", "racer"]):
            ax = axes[i, j]
            d = df[(df.board == b) & (df.variant == "vs " + opp) & (df.kind == "eval")]
            for algo in ["Q-Learning", "SARSA"]:
                a = d[d.algo == algo]
                band(ax, a.episode, a.success, a.success_sd, COLOR[algo], algo)
            base = r[(r.board == b) & (r.variant == "vs " + opp) & (r.algo == "BFS racer agent")]
            if len(base):
                ref_line(ax, base.success.iloc[0], f"BFS racer agent {100 * base.success.iloc[0]:.0f}%")
            ax.set_title(f"{b} vs {opp} opponent")
            ax.set_ylim(-0.03, 1.08)
            ax.xaxis.set_major_locator(MaxNLocator(4))
            if i == 1:
                ax.set_xlabel("Training episode")
        axes[i, 0].set_ylabel("Win rate (greedy test)")
    fig.subplots_adjust(hspace=0.45, top=0.9)
    legend_top(fig, axes.flatten(), ncol=2, y=0.99)
    save(fig, "versus.png")


# ---------- DQN ----------
def dqn():
    df = load_curves("dqn")
    r = rows("dqn")
    if df.empty:
        return
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.2))
    for ax, b in zip(axes, ["B100", "G200", "G400"]):
        d = df[(df.board == b) & (df.kind == "eval")]
        for algo in ["Q-Learning", "DQN", "DQN (one-hot)"]:
            a = d[d.algo == algo]
            band(ax, a.episode, a.moves, a.moves_sd, COLOR[algo], "DQN (look features)" if algo == "DQN" else algo)
        rb = r[(r.board == b) & (r.algo == "BFS (shortest path)")]
        if len(rb):
            bfs = float(rb.moves.iloc[0])
            ref_line(ax, bfs, f"BFS {bfs:.0f} moves", below=True)
        plain_log(ax)
        ax.set_title(b)
        ax.set_xlabel("Training episode")
    axes[0].set_ylabel("Greedy test: moves (log scale)")
    legend_top(fig, axes, ncol=3)
    save(fig, "dqn.png")


# ---------- rewards ----------
REWARDS = ["spec", "sparse", "step", "ladder-hack", "potential"]
RCOLOR = dict(zip(REWARDS, SLOTS))


def rewards():
    df = load_curves("rewards")
    if df.empty:
        return
    ev = df[df.kind == "eval"]
    boards = ["LOOP50", "B50", "B100", "TRAP200"]
    fig, axes = plt.subplots(1, 4, figsize=(14, 3.2))
    for ax, b in zip(axes, boards):
        for rw in REWARDS:
            a = ev[(ev.board == b) & (ev.variant == rw)]
            ax.plot(a.episode, a.moves, color=RCOLOR[rw], label=rw)
        plain_log(ax)
        ax.set_xscale("log")
        ax.set_title(b)
        ax.set_xlabel("Training episode (log scale)")
    axes[0].set_ylabel("Greedy test: moves (log scale)")
    legend_top(fig, axes, ncol=5)
    fig.suptitle("Very many moves = the agent never finishes (it walks a loop that pays, or it is stuck).",
                 y=-0.04, fontsize=8, color=INK2)
    save(fig, "rewards.png")
    lp = rows("loops")
    if not lp.empty:
        fig, ax = plt.subplots(figsize=(6, 2.8))
        share = [e["share_with_positive_loop"] for e in lp.extra]
        labels = [s.split(" ")[0] for s in lp.board]
        ax.bar(labels, share, color=SLOTS[0], width=0.6)
        for i, v in enumerate(share):
            ax.annotate(f"{100 * v:.0f}%", (i, v), xytext=(0, 3), textcoords="offset points", ha="center", fontsize=8, color=INK)
        ax.set_ylim(0, 1.12)
        ax.set_ylabel("Random boards with a loop\nthat pays (spec rewards)")
        ax.set_title("Bigger boards: the spec reward can be hacked")
        ax.grid(axis="x", visible=False)
        save(fig, "loops.png")


# ---------- sweeps ----------
def err_lo(m, sd):
    """Error bar that does not go below a small number (for log axes)."""
    m, sd = np.asarray(m, float), np.asarray(sd, float)
    return np.vstack([np.minimum(sd, m * 0.9), sd])


def sweeps():
    d, l = rows("density"), rows("location")
    if not d.empty and not l.empty:
        fig, axes = plt.subplots(3, 2, figsize=(12.5, 7.2), sharey="row", gridspec_kw={"width_ratios": [3, 1.4]})
        metrics = [("random_moves", "Random agent:\nmoves per game", True),
                   ("steps_to_conv", "Q-Learning: moves of\ntraining until it converged", True),
                   ("paid_loop_share", "Random boards with\na loop that pays", False)]
        for j, r in enumerate([d, l]):
            x = np.arange(len(r))
            for i, (key, ylabel, log) in enumerate(metrics):
                ax = axes[i, j]
                vals = np.array([e[key] for e in r.extra])
                if key == "steps_to_conv":
                    sd = np.array([e.get("steps_to_conv_sd", 0) for e in r.extra])
                    ax.bar(x, vals, width=0.6, color=SLOTS[0], yerr=err_lo(vals, sd), ecolor=AXIS, capsize=0)
                else:
                    ax.bar(x, vals, width=0.6, color=SLOTS[0])
                if log:
                    plain_log(ax, subs=(1,) if key == "steps_to_conv" else (1, 2, 5))
                    if key == "steps_to_conv":
                        ax.set_ylim(100, 200000)
                else:
                    ax.set_ylim(0, 1.05)
                    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{100 * v:.0f}%"))
                ax.set_xticks(x)
                ax.set_xticklabels([b.replace("snakes-", "snakes\n").replace("-", " ") if j else b for b in r.board],
                                   fontsize=8)
                ax.grid(axis="x", visible=False)
                if j == 0:
                    ax.set_ylabel(ylabel)
        axes[0, 0].set_title("Number of snakes (S) and ladders (L), N = 100")
        axes[0, 1].set_title("Place of the 8 snakes, N = 100")
        fig.suptitle("Training uses 5 loop-free boards per setting (3 seeds each). "
                     "The loop share is for 200 random boards with the same setting.", y=0.0, fontsize=8, color=INK2)
        fig.subplots_adjust(hspace=0.35)
        save(fig, "board_layout.png")

    b = os.path.join(RES, "budget.csv")
    if os.path.exists(b):
        df = pd.read_csv(b)
        fig, ax = plt.subplots(figsize=(6, 3.2))
        for algo in ["Q-Learning", "SARSA", "Expected SARSA"]:
            dd = df[df.algo == algo]
            ax.plot(dd.episodes, dd.seeds_best_return, "-o", ms=5, color=COLOR[algo], label=algo, mec="white", mew=1.5)
        ax.set_xscale("log")
        ax.set_ylim(-0.03, 1.05)
        ax.set_xlabel("Training episodes (log scale)")
        ax.set_ylabel("Part of seeds with the best game")
        ax.set_title("B100: how many episodes are enough?")
        ax.legend(loc="lower right")
        save(fig, "budget.png")

    r = rows("size")
    if not r.empty:
        n = np.array([e["n"] for e in r.extra])
        fig, axes = plt.subplots(1, 3, figsize=(13, 3.2))
        steps = np.array([e["steps_to_conv"] for e in r.extra])
        ssd = np.array([e.get("steps_to_conv_sd", 0) for e in r.extra])
        axes[0].errorbar(n, steps, yerr=err_lo(steps, ssd), fmt="-o", color=SLOTS[0], ms=6, mec="white", mew=1.5, ecolor=AXIS)
        axes[0].set_ylabel("Moves of training\nuntil it converged")
        axes[0].set_title("Learning costs more on bigger boards")
        plain_log(axes[0])
        axes[1].errorbar(n, r.conv, yerr=err_lo(r.conv, r.conv_sd), fmt="-o", color=SLOTS[0], ms=6, mec="white", mew=1.5, ecolor=AXIS)
        axes[1].set_ylabel("Episode of convergence")
        axes[1].set_title("Episodes: early games are long")
        plain_log(axes[1])
        axes[2].bar([str(int(v)) for v in n], [e["paid_loop_share"] for e in r.extra], color=SLOTS[0], width=0.6)
        axes[2].yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{100 * v:.0f}%"))
        axes[2].set_ylim(0, 1.05)
        axes[2].set_ylabel("Random boards with\na loop that pays")
        axes[2].set_title("Bigger boards: more reward traps")
        axes[2].set_xlabel("Board size N")
        axes[2].grid(axis="x", visible=False)
        for ax in axes[:2]:
            ax.set_xscale("log")
            ax.set_xticks(n)
            ax.set_xticklabels([str(int(v)) for v in n])
            ax.xaxis.set_minor_formatter(NullFormatter())
            ax.set_xlabel("Board size N (log scale)")
        fig.suptitle("N/12 snakes and N/12 ladders. Training uses 5 loop-free boards per size (3 seeds each).",
                     y=-0.04, fontsize=8, color=INK2)
        fig.subplots_adjust(wspace=0.4)
        save(fig, "size.png")


# ---------- boards ----------
def draw_board(ax, b, paths):
    n = b["n"]
    cols = 6 if n <= 36 else 10
    rows_ = (n + cols - 1) // cols

    def xy(s):
        r = (s - 1) // cols
        c = (s - 1) % cols
        if r % 2 == 1:
            c = cols - 1 - c
        return c + 0.5, r + 0.5

    for s in range(1, n + 1):
        x, y = xy(s)
        face = "#f3f4f6" if ((s - 1) // cols + (s - 1) % cols) % 2 == 0 else "#ffffff"
        if s == n:
            face = "#fde7b0"
        ax.add_patch(Rectangle((x - 0.5, y - 0.5), 1, 1, facecolor=face, edgecolor="#e5e7eb", lw=0.6))
        ax.text(x - 0.42, y + 0.38, str(s), fontsize=6, color=INK2, va="top")
    for f, t in b["jumps"].items():
        f, t = int(f), int(t)
        (x1, y1), (x2, y2) = xy(f), xy(t)
        ladder = t > f
        c = "#16a34a" if ladder else "#dc2626"
        ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle="-|>", mutation_scale=9, lw=1.6, color=c,
                                     connectionstyle="arc3,rad=0.0" if ladder else "arc3,rad=0.25", alpha=0.85))
    for label, c, lw, off in [("bfs", DARK, 1.4, -0.12), ("learned_qlearning", COLOR["Q-Learning"], 2.2, 0.12)]:
        sq = paths.get(label)
        if not sq:
            continue
        pts = [xy(s) for s in sq]
        ax.plot([p[0] + off for p in pts], [p[1] + off for p in pts], "-o", color=c, lw=lw, ms=3.5, alpha=0.9, zorder=5,
                label={"bfs": f"BFS path ({len(sq) - 1} moves)", "learned_qlearning": f"Q-Learning path ({len(sq) - 1} moves)"}[label])
    ax.set_xlim(0, cols)
    ax.set_ylim(0, rows_)
    ax.set_aspect("equal")
    ax.axis("off")


def boards():
    bpath = os.path.join(RES, "boards.json")
    ppath = os.path.join(RES, "paths.json")
    if not os.path.exists(bpath):
        return
    bs = json.load(open(bpath))
    ps = json.load(open(ppath)) if os.path.exists(ppath) else {}
    fig, axes = plt.subplots(1, 3, figsize=(14, 5.2), gridspec_kw={"width_ratios": [0.75, 1, 1]})
    for ax, name in zip(axes, BOARDS):
        if name in bs:
            draw_board(ax, bs[name], ps.get(name, {}))
            ax.set_title(f"{name}: {bs[name]['n']} squares", color=INK)
            ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.01), ncol=1, fontsize=7.5)
    fig.suptitle("Green arrows = ladders, red arrows = snakes. Square 1 is at the bottom left.", y=0.02, fontsize=8, color=INK2)
    save(fig, "boards.png")


if __name__ == "__main__":
    for f in [core_curves, convergence, q_vs_sarsa, stochastic, shield, dynamic, versus, dqn, rewards, sweeps, boards]:
        try:
            f()
        except Exception as e:  # keep going, but say what failed
            print(f"FAILED {f.__name__}: {e!r}")
            raise
