"""Single-thread freestyle probe for opening 3795. Set GOMOKU_BOARD_SIZE=15."""
import re
from unittest.mock import patch

from gomoku.game import BOARD_SIZE, GameState, action_to_str, str_to_action
from gomoku.rapfi_pool import RapfiPool

BASE = "e1 h2 b15 l8 e4"
ROOT = BASE + " g4 e5"


def replay(line, *, complete=False):
    if BOARD_SIZE != 15:
        raise ValueError("set GOMOKU_BOARD_SIZE=15")
    state = GameState.initial()
    for move in line.split():
        action = str_to_action(move)
        if state.is_terminal()[0] or not state.legal_mask()[action]:
            raise ValueError(f"illegal move {move} in {line}")
        state = state.apply(action)
    if complete and state.is_terminal() not in ((True, -1), (True, 0)):
        raise ValueError(f"unfinished game: {line}")
    return state


def search(engine, line, nodes):
    state = replay(line)
    # The normal move reader discards the signed score (including mate distance).
    messages = []
    read = engine._read_line

    def capture(deadline):
        message = read(deadline)
        if message.startswith("MESSAGE Speed"):
            messages.append(message)
        return message

    engine._send(f"INFO max_node {nodes}")
    with patch.object(engine, "_read_line", capture):
        move = engine(state, None)
    score = re.search(r" Eval (\S+)", messages[-1])[1] if messages else "unscored"
    return action_to_str(move), score


def main():
    for nodes in (10000, 50000, 200000, 1000000):
        for line in (ROOT, BASE + " g4", BASE + " l5", BASE + " k7"):
            with RapfiPool(size=1, timeout_ms=60000) as pool, pool.lease() as engine:
                move, score = search(engine, line, nodes)
                print(nodes, line, "=>", move, score, flush=True)
                if line == ROOT:
                    best = move

    for reply in dict.fromkeys((best, "e3", "h5")):
        line = ROOT + " " + reply
        with RapfiPool(size=1, timeout_ms=60000) as pool, pool.lease() as engine:
            while not replay(line).is_terminal()[0]:
                move, score = search(engine, line, nodes)
                line += " " + move
                print(move, score, flush=True)
        end = replay(line, complete=True)
        print(line, end.is_terminal(), flush=True)


if __name__ == "__main__":
    main()
