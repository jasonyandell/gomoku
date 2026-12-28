"""Self-play curves and match scores of scripts/tail_subsample_ab_15x15.sh, from its OUT_DIR.

    .venv/bin/python scripts/tail_subsample_ab_report.py OUT_DIR
"""
import glob
import json
import sys

from wandb.proto import wandb_internal_pb2
from wandb.sdk.internal.datastore import DataStore


def history(run_dir: str) -> list[dict]:
    """Every logged row of the arm's one offline W&B run."""
    (path,) = glob.glob(f"{run_dir}/wandb/offline-run-*/run-*.wandb")
    store, rows = DataStore(), []
    store.open_for_scan(path)
    while True:
        try:
            data = store.scan_data()
        except AssertionError:  # a run still being written ends mid-record
            break
        if data is None:
            break
        rec = wandb_internal_pb2.Record()
        rec.ParseFromString(data)
        if rec.WhichOneof("record_type") == "history":
            rows.append({(i.key or "/".join(i.nested_key)): json.loads(i.value_json)
                         for i in rec.history.item})
    return rows


def window(rows: list[dict], lo: int, hi: int) -> str:
    """Epochs (lo, hi]: means over epochs, game counts pooled over games."""
    rows = [r for r in rows if lo < r.get("epoch", -1) <= hi]
    total = lambda k: sum(r.get(k, 0) for r in rows)
    games, black, white = (total(f"selfplay/{k}") for k in ("new_games", "black_wins", "white_wins"))
    plies = sum(r["selfplay/plies_mean"] * r["selfplay/new_games"]
                for r in rows if "selfplay/plies_mean" in r)

    def mean(key):
        xs = [r[key] for r in rows if isinstance(r.get(key), float) and r[key] == r[key]]
        return sum(xs) / len(xs) if xs else float("nan")
    return (f"{hi:5d} {games:6d} {black:6d} {white:6d} {100 * white / max(black + white, 1):6.1f}% "
            f"{plies / max(games, 1):6.1f} {total('selfplay/new_examples') / max(games, 1):8.1f} "
            f"{mean('loss/value'):7.3f} {mean('loss/policy'):7.3f} {mean('train/sample_reuse_ratio'):6.1f}")


def main(out: str) -> None:
    for arm in ("rails-v0", "rails-v0-tail"):
        rows = history(f"{out}/wandb-{arm}")
        last = max(r.get("epoch", 0) for r in rows)
        print(f"{arm}: {last} epochs\nepoch  games  black  white  share  plies  kept/game    vl      pl  reuse")
        for hi in range(100, last + 1, 50):
            print(window(rows, hi - 100, hi))
    for path in sorted(glob.glob(f"{out}/*.json")):
        print(path.split("/")[-1], open(path).read().strip())


if __name__ == "__main__":
    main(sys.argv[1])
