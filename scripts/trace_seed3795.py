"""Offline White trace. Run with GOMOKU_BOARD_SIZE=15."""
import re
from pathlib import Path

from gomoku.game import BOARD_SIZE, GameState, action_to_str
from scripts.replay_white import read_games


def windows(size):
    for row in range(size):
        for col in range(size):
            for dr, dc in ((0, 1), (1, 0), (1, 1), (1, -1)):
                if 0 <= row + 4*dr < size and 0 <= col + 4*dc < size:
                    yield {size*(row + i*dr) + col + i*dc for i in range(5)}


def trace(opening, game):
    lines = list(windows(BOARD_SIZE))
    state = GameState.initial()
    stones = [set(), set()]
    rows = []
    for ply, move in enumerate((*opening, *game["moves"]), 1):
        assert not state.is_terminal()[0], ply
        assert 0 <= move < BOARD_SIZE**2 and state.legal_mask()[move], ply
        state = state.apply(move)
        own, other = stones[(ply-1) % 2], stones[ply % 2]
        own.add(move)
        threats = set()
        if state.is_terminal()[0]:
            rows.append((move, []))
            continue
        for line in lines:
            if move in line and line.isdisjoint(other):
                missing = line - own
                if len(missing) == 1:
                    threats.update(missing)
        rows.append((move, sorted(threats)))
    assert state.is_terminal() == (True, -1)
    assert game["outcome"] == ("win" if len(rows) % 2 == 0 else "loss")
    return rows


def evaluations(folder, moves):
    logs = list(folder.glob("rapfi-*.log"))
    if not logs:
        return {}
    log, = logs
    records = []
    score = None
    for line in log.read_text().splitlines():
        if line.startswith("MESSAGE Speed"):
            score = line.split(" Eval ")[1].split()[0]
        elif re.fullmatch(r"\d+,\d+", line):
            x, y = map(int, line.split(","))
            records.append((y*BOARD_SIZE + x, score))
            score = None

    # Rapfi also played White in the preceding color-swapped game.
    tail = records[-len(moves[::2]):]
    assert [move for move, _ in tail] == moves[::2]
    return {5 + 2*i: score for i, (_, score) in enumerate(tail)}

def main():
    assert BOARD_SIZE == 15
    data = Path.home() / "data"
    games, openings = read_games(data)
    opening = openings[3795]
    for cap, archive in [(5000, "fixed"), (10000, "swap")]:
        for (training, arm, board, budget), game in games.items():
            if board != opening or budget != cap:
                continue
            folder = data / f"gomoku-white-{archive}" / str(cap) / training / arm
            scores = evaluations(folder / "logs/3795", game["moves"])
            print(cap, training, arm, "White", game["outcome"])
            for ply, (move, threats) in enumerate(trace(board, game), 1):
                cells = map(action_to_str, threats)
                side = "B" if ply % 2 else "W"
                print(ply, side, action_to_str(move), scores.get(ply) or "-", *cells)


if __name__ == "__main__":
    main()
