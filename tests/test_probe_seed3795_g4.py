"""Exercise the real 15x15 rules even when pytest imports the 9x9 stack."""
import os
import subprocess
import sys


def test_probe_replay():
    subprocess.run(
        [sys.executable, "-c", """
import pytest
from scripts.probe_seed3795_g4 import ROOT, replay
from scripts.probe_seed3795_g6 import ROOT as G6
from scripts.probe_seed3795_f5 import ROOT as F5
from gomoku.game import str_to_action

assert F5 == "e1 h2 b15 l8 e4 g4 g6 f5"
assert replay(F5).move_count == 8
for defense in ("e5", "e6", "f6"):
    assert replay(F5 + " " + defense).move_count == 9
    with pytest.raises(ValueError, match="illegal"):
        replay(F5 + " " + defense + " f5")
    with pytest.raises(ValueError, match="unfinished"):
        replay(F5 + " " + defense, complete=True)
win = F5 + " e6 b5 d6 c5 c6 d5 b6 e5"
assert replay(win, complete=True).is_terminal() == (True, -1)
with pytest.raises(ValueError, match="illegal"):
    replay(win + " j4")

assert G6 == "e1 h2 b15 l8 e4 g4 g6"
assert replay(G6).move_count == 7
with pytest.raises(ValueError, match="illegal"):
    replay(G6 + " f5 g6")
with pytest.raises(ValueError, match="unfinished"):
    replay(G6 + " f5", complete=True)


game = G6 + " " + '''f5 e5 f6 h3 e7 e3 e2 f3 g3 g5 g2 d2 f4 f7 j4 f2 e8 d4 c5 b4 d3 i4 c4 b5 b6
g8 e6 c6 c8 d7 d8 a5 c3 b7 d5 f8 e9 e10 f10 c7 g9 f9 h7 h8 j8 k7 k9 j10 l10
i7 l9 l7 m11 n12 k5 i3 m9 d11 c12 m7 j7 j5 k6 j3 h5 l3 k3 i6 i5 k4 m2 n7 o7
l5 m6 i2 h1 l4 l6 l2 l1 n6 j9 n9 i9'''
end = replay(game, complete=True)
assert end.move_count == 92
assert end.is_terminal() == (True, -1)
with pytest.raises(ValueError, match="illegal"):
    replay(game + " o15")

game = G6 + " " + '''e5 f5 h7 d5 c6 d3 c2 f4 f3 d4 d6 f7 e6 b6 d2 e8 d9 f8 f6 e9 d8 d10 c11 g10
e2 h5 i4 f2 f10 e11 e7 c9 b8 f11 c7 a9 b2 a2 e10 h11 h4 g5 j4 k4 d7 g11 i11
d11'''
end = replay(game, complete=True)
assert end.move_count == 55
assert end.is_terminal() == (True, -1)
with pytest.raises(ValueError, match="illegal"):
    replay(game + " o15")

state = replay(ROOT)
assert state.move_count == 7
for plane, moves in enumerate(("h2 l8 g4", "e1 b15 e4 e5")):
    assert set(state.board[plane].nonzero()[0] * 15 + state.board[plane].nonzero()[1]) == {
        str_to_action(move) for move in moves.split()
    }
with pytest.raises(ValueError, match="illegal"):
    replay(ROOT + " e4")
with pytest.raises(ValueError, match="unfinished"):
    replay(ROOT, complete=True)
win = ROOT + " h4 e2 i4 e3"
assert replay(win, complete=True).is_terminal() == (True, -1)
with pytest.raises(ValueError, match="illegal"):
    replay(win + " j4")
"""],
        env=dict(os.environ, GOMOKU_BOARD_SIZE="15"),
        check=True,
    )
