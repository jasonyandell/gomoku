"""Black's ninth move on 3795 after g4 g6 f5. Set GOMOKU_BOARD_SIZE=15."""
from scripts.probe_seed3795_g4 import RapfiPool, action_to_str, replay, search
from scripts.probe_seed3795_g6 import ROOT as G6

ROOT = G6 + " f5"
NODES = 1_000_000


def fresh(line, nodes):
    with RapfiPool(size=1, timeout_ms=120000) as pool, pool.lease() as engine:
        return search(engine, line, nodes)


def play(reply):
    line = ROOT + " " + reply
    with RapfiPool(size=1, timeout_ms=60000) as pool, pool.lease() as engine:
        while not replay(line).is_terminal()[0]:
            move, score = search(engine, line, NODES)
            line += " " + move
            print(move, score, flush=True)
    end = replay(line, complete=True)
    print(line, end.is_terminal(), flush=True)


def main():
    candidates = {"e5": None}
    for nodes in (NODES, 2 * NODES, 5 * NODES):
        move, score = fresh(ROOT, nodes)
        print(nodes, ROOT, move, score, flush=True)
        candidates[move] = None

    with RapfiPool(size=1, timeout_ms=120000) as pool, pool.lease() as engine:
        scores = engine.analyze(replay(ROOT), max_node=NODES, max_pv=5)
        for action, rate in scores.items():
            move = action_to_str(action)
            print("MultiPV", move, rate, flush=True)
            candidates[move] = None

    alternatives = []
    for reply in candidates:
        move, score = fresh(ROOT + " " + reply, NODES)
        print(reply, move, score, flush=True)
        if reply != "e5" and not score.startswith("+M"):
            alternatives.append((int(score), reply))

    # Lower White Eval favors Black. Include a runner-up within 100 points.
    alternatives.sort()
    for score, reply in alternatives[:2]:
        if score <= alternatives[0][0] + 100:
            play(reply)


if __name__ == "__main__":
    main()
