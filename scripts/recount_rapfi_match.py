#!/usr/bin/env python3
"""Recount a match directory written by derby_champ_vs_rapfi_9x9.sh from its saved games.

Replays every game with its own five-in-a-row check (no gomoku import), so the score
does not rest on the match code, and reads the engine's own log for the evaluator it
used and the positions it searched per move.

    python3 scripts/recount_rapfi_match.py sweep_logs/derby_champ_vs_rapfi_20261227
"""
import glob
import json
import re
import statistics
import sys

N = 9


def five(stones: set[int], last: int) -> bool:
    r, c = divmod(last, N)
    for dr, dc in ((0, 1), (1, 0), (1, 1), (1, -1)):
        run = 1
        for s in (1, -1):
            y, x = r + s * dr, c + s * dc
            while 0 <= y < N and 0 <= x < N and y * N + x in stones:
                run += 1
                y, x = y + s * dr, x + s * dc
        if run >= 5:
            return True
    return False


def replay(g: dict) -> str:
    side = [set(g["black"]), set(g["white"])]
    assert len(side[0]) == len(side[1]) and not side[0] & side[1]
    for i, m in enumerate(g["moves"]):
        assert m not in side[0] | side[1], "stone on a stone"
        side[i % 2].add(m)
        if five(side[i % 2], m):
            assert i == len(g["moves"]) - 1, "game went on after five"
            return "win" if (i % 2 == 0) == g["model_is_black"] else "loss"
    assert len(side[0] | side[1]) == N * N, "game stopped early"
    return "draw"


def main(d: str) -> None:
    for path in sorted(glob.glob(f"{d}/*-games.jsonl")):
        cell = path.split("/")[-1].removesuffix("-games.jsonl")
        games = [json.loads(line) for line in open(path)]
        tally = {c: dict(win=0, loss=0, draw=0) for c in ("black", "white")}
        openings: dict[tuple, float] = {}
        for g in games:
            result = replay(g)
            assert result == g["outcome"], "saved outcome is wrong"
            tally["black" if g["model_is_black"] else "white"][result] += 1
            key = (tuple(g["black"]), tuple(g["white"]))
            openings[key] = openings.get(key, 0) + {"win": 1, "draw": 0.5, "loss": 0}[result]
        rec = json.loads(open(f"{d}/{cell}.jsonl").readline())
        assert rec["n_games"] == len(games)
        for c in tally:
            assert rec[c] == list(tally[c].values()), "record and games disagree"
        different = len({json.dumps(g, sort_keys=True) for g in games})
        assert different == rec["different_games"]
        nodes, off, loaded, logs = [], 0, 0, glob.glob(f"{d}/engine-{cell}/*.log")
        for log in logs:
            text = open(log).read()
            off += "Evaluator mix9svq disabled" in text
            loaded += "weight loaded" in text
            for n, unit in re.findall(r"Speed .*Node (\d+)([KMG]?)", text):
                nodes.append(int(n) * {"": 1, "K": 1e3, "M": 1e6, "G": 1e9}[unit])
        score = sum(openings.values())
        better = sum(v > 1 for v in openings.values())
        worse = sum(v < 1 for v in openings.values())
        print(f"{cell}: {len(games)} games, {different} different, {len(openings)} openings, "
              f"score {score:g} ({score / len(games):.0%}); openings better/worse/level "
              f"{better}/{worse}/{len(openings) - better - worse}")
        for c, t in tally.items():
            print(f"  as {c}: {t['win']} won, {t['loss']} lost, {t['draw']} drawn")
        big = [n for n in nodes if n >= 1e4]
        print(f"  Rapfi: {len(logs)} processes, net disabled in {off}, loaded in {loaded}; {len(nodes)} searched "
              f"moves, {len(big)} over 10K positions, median of those {statistics.median(big):,.0f}")


main(sys.argv[1])
