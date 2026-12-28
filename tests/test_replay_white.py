from gomoku.game import BOARD_SIZE
from scripts.replay_white import divergence


def test_identical_game():
    moves = [2, 17, 3, 18, 4]
    assert divergence((0, 15, 1, 16), moves, moves.copy()) is None


def test_white_reply_after_shared_black_move():
    ply, side, low, high, state = divergence((0, 1, 2, 3), [4, 5], [4, 6])
    assert (ply, side, low, high) == (6, "White", 5, 6)
    assert set(state.legal_actions()) == set(range(5, BOARD_SIZE**2))
