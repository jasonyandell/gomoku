"""Unit tests for the --jobs shard distribution (issue #52).

Pure logic only — no GPU/engine. End-to-end parallel execution is covered by a
manual smoke (champion vs native Rapfi); here we pin the invariant that matters:
sharding never loses or duplicates a pair, and shards stay balanced.
"""

from __future__ import annotations

import importlib.util
import os

import pytest

_SPEC = importlib.util.spec_from_file_location(
    "eval_vs_rapfi",
    os.path.join(os.path.dirname(__file__), "..", "scripts", "eval_vs_rapfi.py"),
)
_mod = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(_mod)
_shard_pairs = _mod._shard_pairs


@pytest.mark.parametrize("total_pairs,jobs", [
    (1, 1), (1, 8), (12, 4), (12, 5), (20, 8), (3, 8), (16, 16), (15, 4), (7, 3),
])
def test_shard_pairs_conserves_total(total_pairs, jobs):
    shards = _shard_pairs(total_pairs, jobs)
    assert sum(shards) == total_pairs           # never lose/duplicate a pair
    assert all(c >= 1 for c in shards)           # no empty shards
    assert len(shards) == min(jobs, total_pairs)  # use up to `jobs` shards
    assert max(shards) - min(shards) <= 1         # balanced to within one pair


def test_shard_pairs_single_job_is_one_shard():
    assert _shard_pairs(10, 1) == [10]


def test_shard_pairs_more_jobs_than_pairs():
    # 3 pairs, 8 jobs -> 3 shards of 1 (never spawn idle workers with no games)
    assert _shard_pairs(3, 8) == [1, 1, 1]


def test_match_writes_down_every_game(tmp_path):
    """The saved games recount to the score, start from the pair's shared opening,
    and equal records are what `different_games` calls the same game."""
    import json

    from gomoku.eval import play_match_pickers
    from gomoku.game import GameState

    def first_legal(state, rng):
        return int(state.legal_actions()[0])

    res = play_match_pickers(first_legal, first_legal, n_games=6, seed=3, random_opening_moves=4)
    assert len(res.games) == 6
    assert res.different_games == len(set(res.games)) == 6
    for w, a, b in zip("012", res.games[::2], res.games[1::2]):
        assert (a.black, a.white) == (b.black, b.white), w
        assert (a.model_is_black, b.model_is_black) == (True, False)
    for g in res.games:  # replay: the outcome follows from the moves alone
        state = GameState.initial()
        for pair in zip(g.black, g.white):
            for action in pair:
                state = state.apply(action)
        for action in g.moves:
            state = state.apply(action)
        done, value = state.is_terminal()
        assert done
        last_is_black = len(g.moves) % 2 == 1
        want = "draw" if value != -1.0 else "win" if last_is_black == g.model_is_black else "loss"
        assert g.outcome == want

    # From an empty board the same two players repeat one game per color.
    assert play_match_pickers(first_legal, first_legal, n_games=6).different_games == 2

    out = tmp_path / "games.jsonl"
    rec = {"engine": "rapfi100", "model_sims": 1, "checkpoint": "x"}
    _mod.append_games(str(out), rec, res.games)
    rows = [json.loads(line) for line in out.read_text().splitlines()]
    assert [r["outcome"] for r in rows] == [g.outcome for g in res.games]
