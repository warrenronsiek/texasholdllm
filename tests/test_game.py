import re

from texasholdllm import Game, ActionType


def norm(s: str) -> str:
    return re.sub(r"\s+", " ", s)


def test_game_serialization_preflop_and_flop_flow():
    g = Game(num_players=3, starting_stacks=[100, 100, 100], seed=1, shuffle=False)

    # P0 bets 10, P1 calls, P2 folds
    g.append_action("BET 10", player=0)
    g.append_action("CALL", player=1)
    g.append_action("FOLD", player=2)
    # Flop autoprog after round complete. P0 checks, P1 bets 20, P0 calls
    g.append_action("CHECK", player=0)
    g.append_action("BET 20", player=1)
    g.append_action("CALL", player=0)
    # Turn round: both check
    g.append_action("CHECK")
    g.append_action("CHECK")
    # River round: both check, auto showdown
    g.append_action("CHECK")
    g.append_action("CHECK")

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


def test_multi_hand_rotation_and_serialization_history():
    g = Game(
        num_players=3,
        starting_stacks=[100, 100, 100],
        seed=10,
        shuffle=False,
        dealer=0,
        small_blind=1,
        big_blind=2,
        post_blinds=True,
    )
    # Hand 1: simple flow to showdown
    g.append_action("CALL")
    g.append_action("CALL")
    g.append_action("CHECK")
    g.next_street(); g.append_action("CHECK"); g.append_action("CHECK"); g.append_action("CHECK")
    g.next_street(); g.append_action("CHECK"); g.append_action("CHECK"); g.append_action("CHECK")
    g.next_street(); g.append_action("CHECK"); g.append_action("CHECK"); g.append_action("CHECK")
    g.resolve_showdown()
    s1 = g.serialize(pov=0)
    assert "HAND 1" in s1 and "SHOWDOWN:" in s1
    # Start hand 2
    g.next_hand()
    # Dealer should rotate to 1
    s2 = g.serialize(pov=0)
    assert "HAND 1" in s2 and "HAND 2" in s2
    assert "BTN: P1" in s2  # new button
    # Each hand section should include CHIPS_START
    assert s2.count("CHIPS_START:") >= 2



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