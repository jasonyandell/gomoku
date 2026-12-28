"""Alternate checkpoint order on shared four-stone boards, one engine per pair."""
import argparse
import math
import os
import re
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from statistics import median

from scripts.eval_vs_rapfi import _WORKER, _worker_init, _worker_play, append_games, append_jsonl

ARMS = ("rails-v0", "rails-v0-play")


def schedule(seed, count):
    for index in range(count):
        yield seed + index, ARMS[::-1] if index % 2 else ARMS


def summarize(folder):
    logs = sorted(folder.rglob("rapfi-*.log"))
    times, nodes = [], []
    for log in logs:
        raw = log.read_text()
        if "weight loaded" not in raw:
            raise ValueError(f"No loaded weights in {log}")
        for line in raw.splitlines():
            if line.startswith("MESSAGE Speed "):
                match = re.search(r"Node ([\d.]+)([KMG]?) .*Time (\d+)ms", line)
                if not match:
                    raise ValueError(line)
                number, suffix, ms = match.groups()
                scale = {"": 1, "K": 1000, "M": 10**6, "G": 10**9}
                nodes.append(round(float(number) * scale[suffix]))
                times.append(int(ms))

    def stats(values):
        return [median(values), sorted(values)[math.ceil(.95 * len(values)) - 1], max(values)]

    return dict(weighted_logs=len(logs), searches=len(times), over100=sum(t > 100 for t in times),
                ms=stats(times), nodes=stats(nodes))


def pair(task):
    root, training, seed, order, max_node = task
    results = []
    for arm in order:
        folder = root / training / arm
        logs = folder / "logs" / str(seed)
        logs.mkdir(parents=True)
        os.environ["RAPFI_LOG_DIR"] = str(logs)
        checkpoint = root.parent / f"gomoku-{training}" / f"ema-{arm}-16000.pt"
        if arm not in _WORKER:
            _worker_init(str(checkpoint), 100, 1.5, 0., False, False)
            _WORKER[arm] = _WORKER["picker"]
        _WORKER["picker"] = _WORKER[arm]
        result = _worker_play(dict(rapfi_cmd=str(Path(__file__).with_name("run-rapfi").resolve()),
                                   timeout_ms=60000 if max_node else 100, max_node=max_node, rule=0, size=15, n_games=2,
                                   seed=seed, random_opening_moves=4))
        games = result.pop("games")
        result.update(checkpoint=str(checkpoint), engine=f"rapfi-n{max_node}" if max_node else "rapfi100", max_node=max_node, model_sims=100,
                      seed=seed, order=order, **summarize(logs))
        results.append((arm, result, games))
    return results


def main(root, training, seed, count, jobs, max_node=None):
    tasks = [(root, training, s, order, max_node) for s, order in schedule(seed, count)]
    with ProcessPoolExecutor(jobs) as pool:
        for results in pool.map(pair, tasks):
            for arm, result, games in results:
                folder = root / training / arm
                append_games(str(folder / "games.jsonl"), result, games)
                append_jsonl(str(folder / "results.jsonl"), result)
            print(training, result["seed"], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path, help="Fresh output directory beside gomoku-0200 and gomoku-0286")
    parser.add_argument("training", choices=("0200", "0286"))
    parser.add_argument("seed", type=int, help="First opening seed, incremented per board")
    parser.add_argument("count", type=int, help="Number of boards")
    parser.add_argument("jobs", type=int)
    parser.add_argument("--max-node", type=int, help="Nodes per move with a 60 s safety timeout")
    args = parser.parse_args()
    main(args.root.resolve(), args.training, args.seed, args.count, args.jobs, args.max_node)
