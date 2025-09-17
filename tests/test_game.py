import re

from texasholdllm import Game, ActionType


def norm(s: str) -> str:
    return re.sub(r"\s+", " ", s)


def test_game_serialization_preflop_and_flop_flow():
    g = Game(num_players=3, starting_stacks=[100, 100, 100], seed=1, shuffle=False)

    # P0 bets 10, P1 calls, P2 folds
    g.act_bet(0, 10)
    g.act_call(1)
    g.act_fold(2)
    # Go to flop
    g.next_street()
    # P0 checks, P1 bets 20, P0 calls
    g.act_check(0)
    g.act_bet(1, 20)
    g.act_call(0)
    # Turn and river to reach showdown
    g.next_street()
    g.next_street()
    g.resolve_showdown()

    s = g.serialize(pov=1)
    s = norm(s)
    # POV hole cards must appear
    assert "HOLE:" in s
    # Prefop actions with amounts
    assert "PREFLOP:" in s and "P0:BET10" in s and "P1:CALL10" in s and "P2:FOLD" in s
    # Flop cards and actions
    assert "FLOP:" in s and "FLOP-ACTIONS:" in s and "P0:CHECK" in s and "P1:BET20" in s and "P0:CALL20" in s
    # Pot and stacks reflect movements: preflop 10+10, flop 20+20 => pot awarded at showdown
    assert "STACKS:" in s and "RESULT:" in s and "BTN:" in s and "SB:" in s and "BB:" in s
    # Serialization should not show TO_ACT after game end
    assert "TO_ACT:" not in s


def test_serialize_mid_hand_to_act_marker():
    g = Game(num_players=2, starting_stacks=[50, 50], seed=2, shuffle=False)
    # P0 checks, P1 bets
    g.act_check(0)
    g.act_bet(1, 5)
    mid = g.serialize(pov=0)
    assert "TO_ACT: P0" in mid or "TO_ACT: P1" in mid  # one will be next to act
    assert "RESULT:" not in mid
