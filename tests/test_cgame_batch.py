import pytest

from texasholdllm import Game, batch_append_actions, batch_serialize


def test_batch_append_and_serialize_scalar_inputs():
    games = [Game(2, [50, 50], seed=1, shuffle=False) for _ in range(5)]
    # Apply same actions across all games
    n = batch_append_actions(games, "BET 5")
    assert n == len(games)
    n = batch_append_actions(games, "CALL")
    assert n == len(games)
    # Serialize all from POV 0
    out = batch_serialize(games, 0)
    assert isinstance(out, list) and len(out) == len(games)
    assert all("PREFLOP:" in s for s in out)


def test_batch_append_with_per_item_inputs():
    games = [Game(2, [20, 20], seed=i, shuffle=False) for i in range(4)]
    actions = ["BET 2", "BET 3", "BET 4", "BET 5"]
    players = [0, 0, 0, 0]
    n = batch_append_actions(games, actions, players)
    assert n == 4
    out = batch_serialize(games, [0, 0, 0, 0])
    assert len(out) == 4
    assert "P0:BET2" in out[0]
    assert "P0:BET5" in out[-1]

