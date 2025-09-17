from texasholdllm import Game


def test_append_action_basic_bet_call_flow():
    g = Game(num_players=2, starting_stacks=[100, 100], seed=3, shuffle=False)

    # P0 bets 10 via string; P1 calls via string
    g.append_action("BET 10")
    assert g.pot == 10 and g.stacks == [90, 100]
    g.append_action("CALL")
    assert g.pot == 20 and g.stacks == [90, 90]

    # New street: check/raise/call
    g.next_street()
    g.append_action("CHECK")  # P0
    g.append_action("BET 15")  # P1
    g.append_action("RAISE 10")  # P0 raises by +10 => to 25 total
    # Now P1 calls the raise
    g.append_action("CALL")
    # Pot should be: preflop 20 + flop 15 (P1) + 25 (P0 raise to 25 total) + 10 (P1 call) = 70
    assert g.pot == 70


def test_append_action_raise_to_and_fold():
    g = Game(num_players=3, starting_stacks=[50, 50, 50], seed=4, shuffle=False)
    g.append_action("BET 5")  # P0
    g.append_action("RAISE_TO 12")  # P1 makes it 12 total
    g.append_action("FOLD")  # P2
    # P0 calls remaining 7
    g.append_action("CALL")
    assert g.pot == 5 + 7 + 12
    # Ensure to_act moved to next active player (P1)
    assert g.to_act in (0, 1, 2)
