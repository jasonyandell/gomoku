"""Tail subsampling and attacker-preserve in real self-play games (issue #118).

The unit tests fake the solver, so they missed that a full-breadth veto leaves
both with nothing to do. These play small games with the real Metal oracle."""
import sys

import numpy as np
import pytest

pytest.importorskip("mlx.core")

from gomoku import selfplay_worker
from gomoku import self_play as sp
from gomoku.game import N_ACTIONS

if not sp._can_use_native_mcts(type("E", (), {"evaluate_planes": None})()):
    pytest.skip("the masks live on the native MCTS path", allow_module_level=True)


@pytest.fixture(autouse=True)
def _reset_globals():
    saved = {k: getattr(sp, k) for k in (
        "_VCT_TERMINUS_ENABLED", "_VCT_TERMINUS_BUDGET", "_ORACLE_VETO_ENABLED", "_ORACLE_PLAY_ON",
        "_ATTACKER_PRESERVE_ENABLED", "_TAIL_SUBSAMPLE_KEEP")}
    yield
    for k, v in saved.items():
        setattr(sp, k, v)


class _Uniform:
    """Only an evaluator with `evaluate_planes` gets the native path, the one
    that has the veto and the preserve mask."""

    @staticmethod
    def evaluate_planes(planes):
        n = len(planes)
        return np.full((n, N_ACTIONS), 1.0 / N_ACTIONS, np.float32), np.zeros(n, np.float32)


def _play(monkeypatch, veto, keep, play_on=False, seed=3):
    """(positions where the mover holds a proven win, plies played, examples)."""
    sp.configure_vct_terminus(enabled=False, budget=25)
    sp.configure_oracle_veto(enabled=veto, play_on=play_on)
    sp.configure_attacker_preserve(enabled=True)
    sp.configure_tail_subsample(keep_frac=keep)
    solve, wins = sp._attacker_preserve_solve, []

    def counting(planes_list):
        out = solve(planes_list)
        wins.extend(m for m in out if m is not None)
        return out
    with monkeypatch.context() as m:
        m.setattr(sp, "_attacker_preserve_solve", counting)
        records = sp.generate_games(
            6, _Uniform(), n_simulations=8, wave_size=8, rng=np.random.default_rng(seed),
            temperature_moves=30, augment_symmetries=False)
    examples = [(ex.planes.tobytes(), ex.pi.tobytes(), float(ex.z))
                for r in records for ex in r.examples]
    return len(wins), sum(r.plies for r in records), examples


def test_veto_leaves_no_tail_to_drop(monkeypatch):
    wins, plies, everything = _play(monkeypatch, veto=True, keep=1.0)
    assert wins == 0 and len(everything) == plies
    assert _play(monkeypatch, veto=True, keep=0.0) == (0, plies, everything)


def test_without_the_veto_the_tail_is_dropped(monkeypatch):
    wins, plies, everything = _play(monkeypatch, veto=False, keep=1.0)
    assert wins > 0 and len(everything) == plies
    _, plies_too, contested = _play(monkeypatch, veto=False, keep=0.0)
    assert plies_too == plies and 0 < len(contested) < plies


def test_worker_refuses_the_dead_combination(monkeypatch, tmp_path):
    monkeypatch.setattr(sys, "argv", [
        "selfplay_worker", "--weights-path", str(tmp_path / "w.pt"),
        "--output-dir", str(tmp_path), "--worker-id", "w0",
        "--oracle-veto", "--attacker-preserve", "--tail-subsample", "0.1"])
    with pytest.raises(SystemExit, match="does nothing under a full-breadth"):
        selfplay_worker.main()


def test_play_on_exposes_the_tail_under_veto(monkeypatch):
    wins, plies, everything = _play(monkeypatch, veto=True, keep=1.0, play_on=True, seed=0)
    assert wins > 0 and len(everything) == plies
    other_wins, played, kept = _play(monkeypatch, veto=True, keep=0.0, play_on=True, seed=0)
    assert (other_wins, played) == (wins, plies)
    assert 0 < len(kept) < plies


def test_play_on_keeps_search_only_when_doomed():
    sp.configure_oracle_veto(enabled=True, play_on=True)
    legal = np.array([True, False, True])
    pi = np.array([0.9, 0.0, 0.1], dtype=np.float32)
    np.testing.assert_array_equal(sp._veto_policy(pi, np.array([1, 0, 1]), legal), pi)
    np.testing.assert_array_equal(sp._veto_policy(pi, np.array([1, 0, 0]), legal), [0, 0, 1])
