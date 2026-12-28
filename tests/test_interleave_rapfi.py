import pytest

from scripts.interleave_rapfi import ARMS, schedule, summarize


def test_shared_seeds_alternate():
    assert list(schedule(357, 3)) == [(357, ARMS), (358, ARMS[::-1]), (359, ARMS)]


def test_search_summary(tmp_path):
    log = tmp_path / "rapfi-10.log"
    log.write_text("MESSAGE weight loaded\n"
                   "MESSAGE Speed 123K | Node 14K | Time 100ms\n"
                   "MESSAGE Speed 100K | Node 920 | Time 101ms\n")
    assert summarize(tmp_path) == dict(weighted_logs=1, searches=2, over100=1,
                                       ms=[100.5, 101, 101], nodes=[7460, 14000, 14000])
    log.write_text("MESSAGE Speed 1K | Node 10 | Time 1ms\n")
    with pytest.raises(ValueError, match="weights"):
        summarize(tmp_path)


@pytest.mark.parametrize("limit", [None, 20000])
def test_pair_runs_both_colors_before_switching(tmp_path, monkeypatch, limit):
    from scripts import interleave_rapfi as runner

    calls = []
    monkeypatch.setattr(runner, "_WORKER", dict(zip(ARMS, ("veto", "play"))))
    monkeypatch.setattr(runner, "summarize", lambda logs: {})

    def fake_play(task):
        assert task["max_node"] == limit
        assert task["timeout_ms"] == (60000 if limit else 100)
        calls.append((runner._WORKER["picker"], task["seed"], task["n_games"],
                      task["random_opening_moves"], task["rule"], task["size"]))
        return {"games": ["black", "white"]}

    monkeypatch.setattr(runner, "_worker_play", fake_play)
    for seed, order in schedule(357, 2):
        results = runner.pair((tmp_path, "0200", seed, order, limit))
        assert [arm for arm, _, _ in results] == list(order)
    assert calls == [(arm, seed, 2, 4, 0, 15) for seed, arm in
                     [(357, "veto"), (357, "play"), (358, "play"), (358, "veto")]]
