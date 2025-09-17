from texasholdllm import Game


def test_serialize_shows_opponents_at_showdown_and_blinds():
    g = Game(
        num_players=3,
        starting_stacks=[50, 50, 50],
        seed=5,
        shuffle=False,
        dealer=1,
        small_blind=1,
        big_blind=2,
        post_blinds=True,
    )
    # Simple preflop: next to act after BB calls to see flop, others check/call
    # P0 to act (dealer=1 => sb=2, bb=0, to_act=1+3=1? After blinds to_act=(bb+1)%n -> 1)
    # For deterministic simplicity: everyone calls to see showdown
    g.append_action("CALL", player=g.to_act)
    g.append_action("CALL", player=g.to_act)
    g.append_action("CHECK", player=g.to_act)
    g.next_street()
    g.append_action("CHECK", player=g.to_act)
    g.append_action("CHECK", player=g.to_act)
    g.append_action("CHECK", player=g.to_act)
    g.next_street(); g.append_action("CHECK", player=g.to_act); g.append_action("CHECK", player=g.to_act); g.append_action("CHECK", player=g.to_act)
    g.next_street(); g.append_action("CHECK", player=g.to_act); g.append_action("CHECK", player=g.to_act); g.append_action("CHECK", player=g.to_act)
    g.resolve_showdown()
    s = g.serialize(pov=0)
    assert "BTN: P1" in s and "SB: P2" in s and "BB: P0" in s
    assert "BLINDS: SB=1 BB=2" in s
    assert "SHOWDOWN:" in s  # should show opponent cards

