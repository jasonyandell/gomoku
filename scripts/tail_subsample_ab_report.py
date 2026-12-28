"""Self-play curves and match scores of scripts/tail_subsample_ab_15x15.sh, from its OUT_DIR.

    .venv/bin/python scripts/tail_subsample_ab_report.py OUT_DIR
"""
import argparse
import glob
from pathlib import Path
import json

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
    """Cumulative steps (lo, hi]: means over epochs, game counts pooled over games."""
    rows = [r for r in rows if lo < r.get(STEPS, -1) <= hi]
    total = lambda k: sum(r.get(k, 0) for r in rows)
    games, black, white = (total(f"selfplay/{k}") for k in ("new_games", "black_wins", "white_wins"))
    plies = sum(r["selfplay/plies_mean"] * r["selfplay/new_games"]
                for r in rows if "selfplay/plies_mean" in r)

    def mean(key):
        xs = [r[key] for r in rows if isinstance(r.get(key), (float, int)) and r[key] == r[key]]
        return sum(xs) / len(xs) if xs else float("nan")
    return (f"{hi:5d} {games:6d} {black:6d} {white:6d} {100 * white / max(black + white, 1):6.1f}% "
            f"{plies / max(games, 1):6.1f} {total('selfplay/new_examples') / max(games, 1):8.1f} "
            f"{mean('loss/value'):7.3f} {mean('loss/policy'):7.3f} {mean('train/sample_reuse_ratio'):6.1f}")


STEPS = "train/cumulative_sgd_steps"


def checkpoints(rows: list[dict]) -> dict[int, int]:
    """Map actual trained steps to file numbers. Warm-up consumes epoch IDs."""
    epochs = {}
    for row in rows:
        step = row.get(STEPS, 0)
        if step > 0 and step % 3200 == 0:
            epochs.setdefault(step, row["epoch"])
    return epochs


def prepare(out: Path, epochs: dict, steps: list[int]) -> None:
    import torch

    for step in steps:
        for arm, index in epochs.items():
            epoch = index[step]
            path = out / "sweep_runs" / arm / "checkpoints" / f"epoch{epoch:04d}.pt"
            payload = torch.load(path, map_location="cpu", weights_only=False)
            if payload["epoch"] != epoch:
                raise ValueError(f"wrong epoch in {path}")
            payload["model_state_dict"] = payload.pop("ema_model_state_dict")
            payload.pop("optimizer_state_dict", None)
            torch.save(payload, out / f"ema-{arm}-{step}.pt")
    (out / "steps").write_text("".join(f"{s}\n" for s in steps))


def main(out: Path, prepare_match: bool) -> None:
    arms = (out / "arms").read_text().splitlines()
    runs = {a: history(str(out / f"wandb-{a}")) for a in arms}
    epochs = {a: checkpoints(rows) for a, rows in runs.items()}
    common = set.intersection(*(set(index) for index in epochs.values()))
    if not common:
        raise SystemExit("no shared 3200-step checkpoint yet")
    final = max(common)
    steps = [s for s in (final, final - 6400, final - 12800) if s in common]
    if prepare_match:
        prepare(out, epochs, steps)
    for arm, rows in runs.items():
        print(f"{arm}: steps -> epoch {[(s, epochs[arm][s]) for s in steps]}")
        print("steps  games  black  white  share  plies  kept/game    vl      pl  reuse")
        for hi in range(3200, final + 1, 3200):
            print(window(rows, max(0, hi - 6400), hi))
    for step in steps:
        for a, b in zip(arms[1:], arms):
            path = out / f"{a}-vs-{b}-{step}.json"
            if not path.exists():
                print(path.name, "pending")
                continue
            result = json.loads(path.read_text())
            if result["different_games"] != 400 or result["n_games"] != 400:
                raise ValueError(f"{path}: expected 400 different games")
            score = (result["wins"] + 0.5 * result["draws"]) / 400
            print(path.name, f"{score:.1%}", result)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("--prepare", action="store_true", help="extract matched EMA weights")
    args = parser.parse_args()
    main(args.out, args.prepare)
