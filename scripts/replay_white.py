"""Replay 0377 and 0383 offline. Run with GOMOKU_BOARD_SIZE=15."""
import json
from collections import Counter
from pathlib import Path

from gomoku.game import BOARD_SIZE, GameState, action_to_str, render

# White wins per 100 in TRAINING_WIKI 0383, ordered by increasing budget.
EXPECTED = {
    ("0200", "rails-v0"): (1, 1),
    ("0200", "rails-v0-play"): (4, 6),
    ("0286", "rails-v0"): (3, 1),
    ("0286", "rails-v0-play"): (3, 6),
}


def read_games(data):
    games = {}
    openings = {}
    for archive, starts in [("fixed", (3770, 3820)), ("swap", (3820, 3770))]:
        root = data / f"gomoku-white-{archive}"
        for cap, start in zip((5000, 10000), starts):
            for training, arm in EXPECTED:
                folder = root / str(cap) / training / arm
                results = (folder / "results.jsonl").read_text().splitlines()
                rows = (folder / "games.jsonl").read_text().splitlines()
                assert len(results) == 50 and len(rows) == 100
                for i, line in enumerate(results):
                    seed = start + i
                    assert json.loads(line)["seed"] == seed
                    black, game = map(json.loads, rows[2*i:2*i+2])
                    assert black["model_is_black"] and not game["model_is_black"]
                    assert game["engine"] == f"rapfi-n{cap}" and game["model_sims"] == 100
                    checkpoint = root / f"gomoku-{training}" / f"ema-{arm}-16000.pt"
                    assert Path(game["checkpoint"]) == checkpoint
                    b, w = (sorted(game[color]) for color in ("black", "white"))
                    assert len(b) == len(w) == 2
                    opening = (b[0], w[0], b[1], w[1])
                    assert openings.setdefault(seed, opening) == opening
                    key = (training, arm, opening, cap)
                    assert key not in games
                    games[key] = game
    assert len(set(openings.values())) == len(openings) == 100
    return games, openings


def replay(opening, game):
    state = GameState.initial()
    for move in (*opening, *game["moves"]):
        assert 0 <= move < 225 and state.legal_mask()[move]
        assert not state.is_terminal()[0]
        state = state.apply(move)
    done, value = state.is_terminal()
    assert done and value != 0
    assert game["outcome"] == ("win" if len(game["moves"]) % 2 == 0 else "loss")


def divergence(opening, low, high):
    if low == high:
        return None
    i = next(j for j, (a, b) in enumerate(zip(low, high)) if a != b)
    assert low[:i] == high[:i]
    state = GameState.initial()
    for move in (*opening, *low[:i]):
        state = state.apply(move)
    assert not state.is_terminal()[0]
    assert all(state.legal_mask()[m] for m in (low[i], high[i]))
    return i + 5, "Black" if i % 2 == 0 else "White", low[i], high[i], state


def main():
    assert BOARD_SIZE == 15
    games, openings = read_games(Path.home() / "data")
    example = None
    print("|Training|Arm|Opening seed|White 5k → 10k|Ply|Side|5k|10k|")
    print("|---|---|---:|---|---:|---|---|---|")
    for (training, arm), expected in EXPECTED.items():
        wins = Counter()
        for seed, opening in sorted(openings.items()):
            low, high = [games[training, arm, opening, cap] for cap in (5000, 10000)]
            for cap, game in [(5000, low), (10000, high)]:
                replay(opening, game)
                wins[cap] += game["outcome"] == "win"
            if low["outcome"] == high["outcome"]:
                continue
            ply, side, a, b, state = divergence(opening, low["moves"], high["moves"])
            label = "play-on" if arm.endswith("-play") else "veto"
            result = low["outcome"] + " → " + high["outcome"]
            print(f"|{training}|{label}|{seed}|{result}|{ply}|{side}|{action_to_str(a)}|{action_to_str(b)}|")
            if example is None and label == "play-on" and high["outcome"] == "win":
                example = training, seed, side, state
        assert (wins[5000], wins[10000]) == expected
    training, seed, side, state = example
    print(f"\n{training} play-on, seed {seed}, X = {side} to move\n")
    print(render(state))


if __name__ == "__main__":
    main()
