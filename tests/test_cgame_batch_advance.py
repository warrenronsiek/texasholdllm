from texasholdllm import Game, batch_next_street, batch_resolve_showdown


def test_batch_next_street_and_resolve():
    games = [Game(2, [20, 20], seed=i, shuffle=False) for i in range(3)]
    # Preflop: bet/call to build some pot
    for g in games:
        g.append_action("BET 2")
        g.append_action("CALL")
    # Advance to river in batch
    batch_next_street(games)  # flop
    batch_next_street(games)  # turn
    batch_next_street(games)  # river
    w, s = batch_resolve_showdown(games)
    assert len(w) == 3 and len(s) == 3
    assert all(g.ended for g in games)

