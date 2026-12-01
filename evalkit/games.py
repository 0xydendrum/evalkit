"""Game-style puzzles with computed answers (first built 2026-11-19): small video-game states a model has to read,
plan in or simulate. Generated from a fixed seed like fresh.py, so no model can have memorised them.

Two tasks:
  strategy_games()    maze (shortest route length, BFS), tic-tac-toe (the single winning square), nim (any move that
                      leaves nim-sum 0; checked by a verifier, so every winning move scores), connect four (the column
                      that wins now)
  simulation_games()  robot on a grid (final square and facing after a command string, walls block moves),
                      2048 (the row after one swipe), text adventure (inventory after a sequence of events)
Answers end with 'ANSWER: <answer>' and are scored by fresh.final_answer, or by a per-type verifier where several
answers are correct (metadata 'verify').
"""
import random
import re
from collections import deque

from inspect_ai import Task
from inspect_ai.dataset import MemoryDataset, Sample
from inspect_ai.scorer import CORRECT, INCORRECT, Score, accuracy, scorer, stderr

from .fresh import RULE, _norm, answer_line

SEED = 20261119
PER_TYPE = 60


# ---------------- strategy ----------------
def g_maze(r):
    """W x H grid, walls '#', open '.', start S, goal G; answer = fewest moves (up/down/left/right)."""
    w, h = r.randint(7, 10), r.randint(5, 8)
    while True:
        g = [["#" if r.random() < 0.28 else "." for _ in range(w)] for _ in range(h)]
        cells = [(y, x) for y in range(h) for x in range(w) if g[y][x] == "."]
        if len(cells) < 10:
            continue
        s, t = r.sample(cells, 2)
        dist = {s: 0}
        q = deque([s])
        while q:
            y, x = q.popleft()
            for dy, dx in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                ny, nx = y + dy, x + dx
                if 0 <= ny < h and 0 <= nx < w and g[ny][nx] == "." and (ny, nx) not in dist:
                    dist[(ny, nx)] = dist[(y, x)] + 1
                    q.append((ny, nx))
        if t in dist and dist[t] >= 6:
            g[s[0]][s[1]], g[t[0]][t[1]] = "S", "G"
            board = "\n".join("".join(row) for row in g)
            q = (f"Maze ('#' = wall, '.' = open floor). You start on S and can move one square up, down, left or right "
                 f"per move, never through walls or off the grid. What is the fewest number of moves to reach G?\n\n"
                 f"```\n{board}\n```")
            return q, str(dist[t]), {}


LINES = [(0, 1, 2), (3, 4, 5), (6, 7, 8), (0, 3, 6), (1, 4, 7), (2, 5, 8), (0, 4, 8), (2, 4, 6)]


def g_tictactoe(r):
    """A position where X (to move) has exactly one immediately winning square; answer = its number 1-9."""
    while True:
        b = [" "] * 9
        nx = r.randint(2, 4)
        cells = r.sample(range(9), nx * 2)             # equal counts: X moves first, so X is to move
        for i, c in enumerate(cells):
            b[c] = "X" if i % 2 == 0 else "O"
        if b.count("X") != nx or b.count("O") != nx:
            continue
        if any(all(b[i] == p for i in ln) for ln in LINES for p in "XO"):
            continue                                     # game already over
        wins = [c for c in range(9) if b[c] == " " and any(
            all((b[i] == "X") or i == c for i in ln) and c in ln for ln in LINES)]
        if len(wins) == 1:
            rows = [" | ".join(b[3 * k + j] if b[3 * k + j] != " " else str(3 * k + j + 1) for j in range(3)) for k in range(3)]
            board = "\n---------\n".join(rows)
            q = (f"Tic-tac-toe. Empty squares show their number (1-9, left to right, top to bottom). It is X's turn. "
                 f"Exactly one move wins the game for X immediately. Which square number is it?\n\n```\n{board}\n```")
            return q, str(wins[0] + 1), {}


def g_nim(r):
    """Nim (last stone wins), first player to move in a winning position; any move leaving nim-sum 0 is correct."""
    while True:
        heaps = [r.randint(1, 12) for _ in range(r.randint(3, 4))]
        x = 0
        for hp in heaps:
            x ^= hp
        if x:
            break
    good = sorted({f"heap {i + 1} take {hp - (hp ^ x)}" for i, hp in enumerate(heaps) if (hp ^ x) < hp})
    q = (f"Nim: heaps of stones {', '.join(f'heap {i + 1} = {hp}' for i, hp in enumerate(heaps))}. Players take turns; "
         f"a turn removes one or more stones from a single heap; whoever takes the last stone wins. It is your turn. "
         f"Give a move that guarantees you can win with perfect play, written as: heap <number> take <count>")
    return q, good[0], {"verify": "nim", "heaps": heaps}


def _c4_winner(cols, rows=6):
    grid = {}
    for (c, p), _ in zip(cols, range(len(cols))):
        hgt = sum(1 for (cc, _) in grid if cc == c)
        grid[(c, hgt)] = p
    return grid


def _c4_wins(grid, p):
    for (c, rr), q in grid.items():
        if q != p:
            continue
        for dc, dr in ((1, 0), (0, 1), (1, 1), (1, -1)):
            if all(grid.get((c + k * dc, rr + k * dr)) == p for k in range(4)):
                return True
    return False


def g_connect4(r):
    """7 columns x 6 rows; Red to move has exactly one column that wins at once; answer = column 1-7."""
    while True:
        moves = []
        heights = [0] * 7
        grid = {}
        ok = True
        for i in range(r.randint(8, 16)):
            p = "R" if i % 2 == 0 else "Y"
            c = r.choice([k for k in range(7) if heights[k] < 6])
            grid[(c, heights[c])] = p
            heights[c] += 1
            moves.append(c)
            if _c4_wins(grid, p):
                ok = False
                break
        if not ok or len(moves) % 2 == 1:      # Red moves first, so Red is to move after an even count
            continue
        wins = []
        for c in range(7):
            if heights[c] < 6:
                g2 = dict(grid)
                g2[(c, heights[c])] = "R"
                if _c4_wins(g2, "R"):
                    wins.append(c)
        if len(wins) == 1:
            rows = []
            for rr in range(5, -1, -1):
                rows.append(" ".join(grid.get((c, rr), ".") for c in range(7)))
            board = "\n".join(rows) + "\n1 2 3 4 5 6 7"
            q = (f"Connect Four on 7 columns x 6 rows (R = red, Y = yellow, '.' = empty; pieces fall to the lowest empty "
                 f"square of a column). It is Red's turn and exactly one column wins immediately (four in a row "
                 f"horizontally, vertically or diagonally). Which column number?\n\n```\n{board}\n```")
            return q, str(wins[0] + 1), {}


# ---------------- simulation ----------------
DIRS = ["north", "east", "south", "west"]
STEP = {"north": (-1, 0), "east": (0, 1), "south": (1, 0), "west": (0, -1)}


def g_robot(r):
    """Robot on a grid with walls follows F (forward), L, R (turn); a blocked F does nothing. Answer 'row,col facing'."""
    w, h = r.randint(5, 7), r.randint(5, 7)
    walls = {(y, x) for y in range(h) for x in range(w) if r.random() < 0.15}
    free = [(y, x) for y in range(h) for x in range(w) if (y, x) not in walls]
    pos = r.choice(free)
    face = r.choice(DIRS)
    cmds = "".join(r.choice("FFFLR") for _ in range(r.randint(10, 16)))
    y, x, f = pos[0], pos[1], DIRS.index(face)
    for c in cmds:
        if c == "L":
            f = (f - 1) % 4
        elif c == "R":
            f = (f + 1) % 4
        else:
            dy, dx = STEP[DIRS[f]]
            ny, nx = y + dy, x + dx
            if 0 <= ny < h and 0 <= nx < w and (ny, nx) not in walls:
                y, x = ny, nx
    rows = []
    for yy in range(h):
        rows.append("".join("#" if (yy, xx) in walls else ("R" if (yy, xx) == pos else ".") for xx in range(w)))
    board = "\n".join(rows)
    q = (f"A robot R stands on this grid ('#' = wall). Rows and columns are numbered from 1 at the top-left. It faces "
         f"{face}. It runs the commands {cmds} in order: F = move one square forward (if a wall or the edge is in the "
         f"way, it stays put), L = turn left 90 degrees, R = turn right 90 degrees. Where does it end and which way does "
         f"it face? Answer as: row,column direction (for example 2,5 north)\n\n```\n{board}\n```")
    return q, f"{y + 1},{x + 1} {DIRS[f]}", {}


def _swipe_left(row):
    tiles = [t for t in row if t]
    out, i = [], 0
    while i < len(tiles):
        if i + 1 < len(tiles) and tiles[i] == tiles[i + 1]:
            out.append(tiles[i] * 2)
            i += 2
        else:
            out.append(tiles[i])
            i += 1
    return out + [0] * (len(row) - len(out))


def g_2048(r):
    """One row of 2048 and a swipe; answer = the row after the swipe (no new tile)."""
    row = [r.choice([0, 0, 2, 2, 4, 4, 8, 16, 32]) for _ in range(4)]
    if sum(1 for t in row if t) < 2:
        row[r.randrange(4)] = 2
        row[r.randrange(4)] = 2
    d = r.choice(["left", "right"])
    after = _swipe_left(row) if d == "left" else _swipe_left(row[::-1])[::-1]
    show = lambda rw: "[" + ", ".join(str(t) for t in rw) + "]"
    q = (f"In the game 2048, a row of four squares reads {show(row)} (0 = empty). The player swipes {d}: tiles slide as "
         f"far as they can that way, and two equal tiles that collide merge into one tile of their sum (each tile merges "
         f"at most once per swipe, and merges happen starting from the side being swiped toward). No new tile appears. "
         f"What does the row read after the swipe? Answer as a list like [4, 2, 0, 0].")
    return q, show(after), {}


ITEMS = ["lantern", "rope", "brass key", "map", "apple", "coin", "shovel", "feather", "compass", "torch"]
ROOMS = ["hall", "library", "cellar", "garden", "kitchen", "tower"]


def g_adventure(r):
    """A text-adventure log; answer = the inventory at the end, items in alphabetical order."""
    inv, room = set(), r.choice(ROOMS)
    floor = {rm: set() for rm in ROOMS}
    for it in r.sample(ITEMS, 6):
        floor[r.choice(ROOMS)].add(it)
    floor[room] |= {r.choice(ITEMS)}
    log = [f"You are in the {room}."]
    for _ in range(r.randint(8, 12)):
        act = r.random()
        if act < 0.4 and floor[room]:
            it = r.choice(sorted(floor[room]))
            floor[room].discard(it)
            inv.add(it)
            log.append(f"You pick up the {it}.")
        elif act < 0.6 and inv:
            it = r.choice(sorted(inv))
            inv.discard(it)
            floor[room].add(it)
            log.append(f"You drop the {it}.")
        elif act < 0.7 and inv:
            it = r.choice(sorted(inv))
            inv.discard(it)
            log.append(f"You give the {it} to a passing merchant.")
        else:
            room = r.choice([x for x in ROOMS if x != room])
            here = sorted(floor[room])
            log.append(f"You walk to the {room}." + (f" You see: {', '.join(here)}." if here else ""))
    ans = ", ".join(sorted(inv)) if inv else "nothing"
    q = ("Text adventure log:\n" + "\n".join(f"- {line}" for line in log) +
         "\n\nWhat are you carrying at the end? List the items in alphabetical order separated by commas, or answer "
         "nothing.")
    return q, ans, {}


STRATEGY = {"maze": g_maze, "tictactoe": g_tictactoe, "nim": g_nim, "connect4": g_connect4}
SIMULATION = {"robot": g_robot, "2048": g_2048, "adventure": g_adventure}


def _samples(gens, seed):
    r = random.Random(seed)
    out = []
    for ptype, gen in gens.items():
        seen, i, tries = set(), 0, 0
        while i < PER_TYPE:
            tries += 1
            if tries > PER_TYPE * 50:
                raise RuntimeError(f"game type {ptype}: too few distinct items")
            q, a, extra = gen(r)
            if q in seen:
                continue
            seen.add(q)
            out.append(Sample(id=f"{ptype}-{i:03d}", input=f"{q}\n\n{RULE}", target=a,
                              metadata={"ptype": ptype, "fresh": True, **extra}))
            i += 1
    return out


def verify_nim(heaps, got):
    m = re.search(r"heap\s*(\d+)\D+?(?:take|remove)\s*(\d+)", got, re.I)
    if not m:
        return False
    i, n = int(m.group(1)) - 1, int(m.group(2))
    if not (0 <= i < len(heaps) and 1 <= n <= heaps[i]):
        return False
    hs = list(heaps)
    hs[i] -= n
    x = 0
    for hp in hs:
        x ^= hp
    return x == 0


@scorer(metrics=[accuracy(), stderr()])
def game_answer():
    async def score(state, target):
        text = state.output.completion or ""
        found = re.findall(r"ANSWER:\s*(.+)", text, flags=re.I)
        got = found[-1].strip() if found else ""
        md = state.metadata or {}
        if not found:
            ok = False
        elif md.get("verify") == "nim":
            ok = verify_nim(md["heaps"], got)
        else:
            ok = _norm(got, False) == _norm(target.text, False)
        return Score(value=CORRECT if ok else INCORRECT, answer=got, explanation=None if found else "no ANSWER line")
    return score


def strategy_games():
    return Task(dataset=MemoryDataset(_samples(STRATEGY, SEED + 2), name="strategy_games"), solver=answer_line(),
                scorer=game_answer())


def simulation_games():
    return Task(dataset=MemoryDataset(_samples(SIMULATION, SEED + 3), name="simulation_games"), solver=answer_line(),
                scorer=game_answer())


if __name__ == "__main__":
    import sys
    sys.stdout.reconfigure(encoding="utf-8")
    for gens, seed in ((STRATEGY, SEED + 2), (SIMULATION, SEED + 3)):
        s = _samples(gens, seed)
        print(f"{len(s)} items")
        shown = set()
        for x in s:
            if x.metadata["ptype"] not in shown:
                shown.add(x.metadata["ptype"])
                print(f"--- {x.id} target={x.target!r}\n{x.input.split(chr(10) + chr(10) + RULE)[0]}\n")
