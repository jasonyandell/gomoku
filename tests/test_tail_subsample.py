"""Tail-subsampling knob (issue #116, rails-v0 hopeless-tail buffer-tilt cure):
subsample the low-entropy forced-win tail (recorded plies at/after the mover's
clean proven VCT) so it can't dominate the replay buffer. Pre-decision plies are
always kept; the default (keep=1.0) is byte-identical self-play.

Deterministic unit tests of the pure keep-mask logic + the configure global — no
MLX/Metal, no gen. Mirrors tests/test_attacker_preserve.py. The real end-to-end
buffer-rebalance effect is gated by the live run (white-share + loss/value) and
scripts/rails_smoke_check.py.
"""
from __future__ import annotations

import numpy as np
import pytest

from gomoku import self_play as sp


@pytest.fixture(autouse=True)
def _reset_tail_global():
    keep = sp._TAIL_SUBSAMPLE_KEEP
    yield
    sp._TAIL_SUBSAMPLE_KEEP = keep


def test_default_off_and_configure():
    assert sp._TAIL_SUBSAMPLE_KEEP == 1.0            # default OFF = byte-identical
    sp.configure_tail_subsample(keep_frac=0.3)
    assert sp._TAIL_SUBSAMPLE_KEEP == 0.3
    sp.configure_tail_subsample(keep_frac=None)      # None leaves it unchanged
    assert sp._TAIL_SUBSAMPLE_KEEP == 0.3
    sp.configure_tail_subsample(keep_frac=1.0)
    assert sp._TAIL_SUBSAMPLE_KEEP == 1.0


@pytest.mark.parametrize("bad", [-0.1, 1.5, 2.0])
def test_configure_rejects_out_of_range(bad):
    with pytest.raises(ValueError):
        sp.configure_tail_subsample(keep_frac=bad)


def test_keep_all_when_off_draws_no_rng():
    # keep_frac >= 1.0 must keep everything AND draw no rng (byte-identical).
    class _NoDrawRng:
        def random(self):  # pragma: no cover - must never be called
            raise AssertionError("rng.random() called on the off (keep=1.0) path")

    keep = sp._tail_keep_mask(10, tail_start=4, keep_frac=1.0, rng=_NoDrawRng())
    assert keep == [True] * 10


def test_keep_all_when_never_decided_draws_no_rng():
    # tail_start None (mover never had a proven win) => whole game kept, no rng.
    class _NoDrawRng:
        def random(self):  # pragma: no cover
            raise AssertionError("rng.random() called when tail_start is None")

    keep = sp._tail_keep_mask(7, tail_start=None, keep_frac=0.0, rng=_NoDrawRng())
    assert keep == [True] * 7


def test_pre_decision_plies_always_kept():
    # The invariant: no pre-decision (contested) ply is ever dropped, even at
    # keep_frac=0.0 (drop the ENTIRE tail).
    rng = np.random.default_rng(0)
    n, tail_start = 12, 5
    keep = sp._tail_keep_mask(n, tail_start=tail_start, keep_frac=0.0, rng=rng)
    assert all(keep[:tail_start])                    # contested prefix intact
    assert not any(keep[tail_start:])                # keep_frac=0 drops all tail


def test_keep_frac_one_edge_via_tail_start_zero():
    # tail_start=0 (decided from the first ply) + keep_frac=0 => everything dropped.
    rng = np.random.default_rng(0)
    keep = sp._tail_keep_mask(6, tail_start=0, keep_frac=0.0, rng=rng)
    assert keep == [False] * 6


def test_reproducible_given_seed():
    a = sp._tail_keep_mask(50, 10, 0.5, np.random.default_rng(123))
    b = sp._tail_keep_mask(50, 10, 0.5, np.random.default_rng(123))
    assert a == b                                    # deterministic given rng seed


def test_partial_keep_is_between_and_stochastic():
    # keep_frac=0.5 over a long tail keeps roughly half; strictly between the
    # all-kept prefix and a fully-dropped tail. Statistical, wide tolerance.
    rng = np.random.default_rng(7)
    n, tail_start, kf = 5, 5, 0.5           # 5 contested + 1000 tail plies
    tail_n = 1000
    keep = sp._tail_keep_mask(tail_start + tail_n, tail_start, kf, rng)
    assert all(keep[:tail_start])
    kept_tail = sum(keep[tail_start:])
    assert 0 < kept_tail < tail_n                    # neither all nor none
    assert abs(kept_tail / tail_n - kf) < 0.1        # ~half, loosely
