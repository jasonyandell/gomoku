"""A match says how many of its games were different, and warns when most were repeats.

In June 2026 "the champion lost 40-0 to its own seed" re-ranked our 15x15 nets, and in July
"0 wins in 120 games" closed a 9x9 recipe. Both ran from an empty board, and a net always
plays its most-visited move, so each match was two games, twenty times each. From 200 varied
openings the champion beat that seed, and the July net was close behind its control.
"""
from __future__ import annotations

import json

import numpy as np

from gomoku.arena import PickerAgent, play_matches_batched
from gomoku.arena import main as arena_main
from gomoku.baselines import random_player
from gomoku.eval import play_match_pickers
from gomoku.match import _format_result
from gomoku.model import build_model, save_checkpoint


def _first_free(state, rng):
    """Always the first free cell from the middle of the board on: no chance in it."""
    legal = np.flatnonzero(state.legal_mask())
    return int(min(legal, key=lambda a: (abs(int(a) - state.board[0].size // 2), a)))


def test_two_players_without_chance_from_an_empty_board_play_two_games():
    r = play_match_pickers(_first_free, _first_free, n_games=10, seed=0)
    assert (r.n_games, r.different_games) == (10, 2)


def test_varied_openings_give_different_games():
    r = play_match_pickers(_first_free, _first_free, n_games=10, seed=0, random_opening_moves=4)
    assert r.different_games == 10


def test_a_player_with_chance_in_it_plays_different_games():
    assert play_match_pickers(random_player, random_player, n_games=6, seed=0).different_games == 6


def test_the_batched_arena_counts_the_same_way():
    def agent(p):
        return PickerAgent(p, label="p")
    assert play_matches_batched(agent(_first_free), agent(_first_free), n_games=10, seed=0).different_games == 2
    assert play_matches_batched(agent(_first_free), agent(_first_free), n_games=10, seed=0,
                                random_opening_moves=4).different_games == 10


def test_the_printed_result_shows_the_count():
    r = play_match_pickers(_first_free, _first_free, n_games=4, seed=0)
    assert "2 different" in _format_result("a", "b", r)


def test_a_match_of_repeats_is_flagged_and_a_real_one_is_not():
    repeats = play_match_pickers(_first_free, _first_free, n_games=10, seed=0)
    assert "only 2 of these 10 games" in repeats.repeat_warning
    assert repeats.repeat_warning in _format_result("a", "b", repeats)
    varied = play_match_pickers(_first_free, _first_free, n_games=10, seed=0, random_opening_moves=4)
    assert varied.repeat_warning is None
    assert "WARNING" not in _format_result("a", "b", varied)


def test_the_arena_command_warns_when_two_nets_start_from_an_empty_board(capsys, tmp_path):
    net = str(tmp_path / "tiny.pt")
    save_checkpoint(net, build_model("tiny"), epoch=0, total_games=0)
    spec = f"model:checkpoint={net},sims=2"
    match = [spec, "vs", spec, "--n-games", "8", "--device", "cpu", "--json"]
    assert arena_main(match) == 0
    repeats = capsys.readouterr()
    assert json.loads(repeats.out)["different_games"] == 2
    assert "only 2 of these 8 games" in repeats.err
    assert arena_main(match + ["--random-opening-moves", "4"]) == 0
    varied = capsys.readouterr()
    assert json.loads(varied.out)["different_games"] == 8
    assert "WARNING" not in varied.err
