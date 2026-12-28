"""Exercise the real 15x15 rules even when pytest imports the 9x9 stack."""
import os
import subprocess
import sys


def test_probe_replay():
    subprocess.run(
        [sys.executable, "-c", """
import pytest
from scripts.probe_seed3795_g4 import ROOT, replay
from gomoku.game import str_to_action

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
