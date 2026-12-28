"""White's eighth move after Black's g6 on 3795 (15x15 freestyle)."""
from gomoku.game import action_to_str
from scripts.probe_seed3795_g4 import BASE, RapfiPool, replay, search

ROOT = BASE + " g4 g6"
BUDGETS = (10000, 50000, 200000, 1000000)


def play(reply):
    line = ROOT + " " + reply
    with RapfiPool(size=1, timeout_ms=60000) as pool, pool.lease() as engine:
        while not replay(line).is_terminal()[0]:
            move, score = search(engine, line, BUDGETS[-1])
            line += " " + move
            print(move, score, flush=True)
    end = replay(line, complete=True)
    print(line, end.is_terminal(), flush=True)


def main():
    for nodes in BUDGETS:
        with RapfiPool(size=1, timeout_ms=60000) as pool, pool.lease() as engine:
            best, score = search(engine, ROOT, nodes)
            print(nodes, ROOT, best, score, flush=True)
    with RapfiPool(size=1, timeout_ms=60000) as pool, pool.lease() as engine:
        scores = engine.analyze(replay(ROOT), max_node=BUDGETS[-1], max_pv=2)
        for action, rate in scores.items():
            print("MultiPV", action_to_str(action), rate, flush=True)
    for reply in ("e5", "e6", "h4"):
        with RapfiPool(size=1, timeout_ms=60000) as pool, pool.lease() as engine:
            print(reply, search(engine, ROOT + " " + reply, BUDGETS[-1]), flush=True)
    # Include the separate two-line search's favorite as a control.
    for reply in dict.fromkeys((best, "e5")):
        play(reply)


if __name__ == "__main__":
    main()
