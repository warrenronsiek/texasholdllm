import re
import pytest
import numpy as np

from texasholdllm import Game, batch_append_actions


def norm(s: str) -> str:
    return re.sub(r"\s+", " ", s)


@pytest.fixture()
def game3_100_seed1():
    return Game(num_players=3, starting_stacks=[100, 100, 100], seed=1, shuffle=False)


@pytest.fixture()
def preflop_bet_call_fold(game3_100_seed1):
    g = game3_100_seed1
    g.append_action("BET 10", player=0)
    g.append_action("CALL", player=1)
    g.append_action("FOLD", player=2)
    return g


def test_game_serialization_preflop_and_flop_flow(preflop_bet_call_fold):
    g = preflop_bet_call_fold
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


@pytest.fixture()
def game2_50_seed2_midhand():
    g = Game(num_players=2, starting_stacks=[50, 50], seed=2, shuffle=False)
    g.append_action("CHECK", player=0)
    g.append_action("BET 5", player=1)
    return g


def test_serialize_mid_hand_to_act_marker(game2_50_seed2_midhand):
    g = game2_50_seed2_midhand
    mid = g.serialize(pov=0)
    assert "TO_ACT: P0" in mid or "TO_ACT: P1" in mid  # one will be next to act
    assert "RESULT:" not in mid


@pytest.fixture()
def three_player_session_after_hand1():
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
    g.append_action("CALL"); g.append_action("CALL"); g.append_action("CHECK")
    # Flop/turn/river: all check; auto showdown
    g.append_action("CHECK"); g.append_action("CHECK"); g.append_action("CHECK")
    g.append_action("CHECK"); g.append_action("CHECK"); g.append_action("CHECK")
    g.append_action("CHECK"); g.append_action("CHECK"); g.append_action("CHECK")
    return g


def test_multi_hand_rotation_and_serialization_history(three_player_session_after_hand1):
    g = three_player_session_after_hand1
    s1 = g.serialize(pov=0)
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

@pytest.fixture()
def game2_100_seed3():
    return Game(num_players=2, starting_stacks=[100, 100], seed=3, shuffle=False)


def test_append_action_basic_bet_call_flow(game2_100_seed3):
    g = game2_100_seed3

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


@pytest.fixture()
def game3_50_seed4():
    g = Game(num_players=3, starting_stacks=[50, 50, 50], seed=4, shuffle=False)
    g.append_action("BET 5")  # P0
    g.append_action("RAISE_TO 12")  # P1 makes it 12 total
    g.append_action("FOLD")  # P2
    # P0 calls remaining 7
    g.append_action("CALL")
    return g


def test_append_action_raise_to_and_fold_pot(game3_50_seed4):
    assert game3_50_seed4.pot == 5 + 7 + 12

def test_append_action_raise_to_and_fold_action(game3_50_seed4):
    assert game3_50_seed4.to_act in (0, 1, 2)


@pytest.fixture()
def blinds_showdown_game():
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
    # Everyone calls/checks through to showdown
    g.append_action("CALL", player=g.to_act)
    g.append_action("CALL", player=g.to_act)
    g.append_action("CHECK", player=g.to_act)
    g.append_action("CHECK", player=g.to_act); g.append_action("CHECK", player=g.to_act); g.append_action("CHECK", player=g.to_act)
    g.append_action("CHECK", player=g.to_act); g.append_action("CHECK", player=g.to_act); g.append_action("CHECK", player=g.to_act)
    g.append_action("CHECK", player=g.to_act); g.append_action("CHECK", player=g.to_act); g.append_action("CHECK", player=g.to_act)
    return g


def test_serialize_shows_opponents_at_showdown_and_blinds(blinds_showdown_game):
    g = blinds_showdown_game
    s = g.serialize(pov=0)
    assert "BTN: P1" in s and "SB: P2" in s and "BB: P0" in s
    assert "BLINDS: SB=1 BB=2" in s
    assert "SHOWDOWN:" in s  # should show opponent cards


def test_append_action_auto_next_hand_after_showdown():
    g = Game(num_players=2, starting_stacks=[50, 50], seed=6, shuffle=False, auto_next_hand=True)
    # Preflop: check-check
    g.append_action("CHECK", player=0)
    g.append_action("CHECK", player=1)
    # Flop: check-check
    g.append_action("CHECK", player=g.to_act)
    g.append_action("CHECK", player=g.to_act)
    # Turn: check-check
    g.append_action("CHECK", player=g.to_act)
    g.append_action("CHECK", player=g.to_act)
    # River: final two checks should trigger showdown and then next hand automatically
    g.append_action("CHECK", player=g.to_act)
    g.append_action("CHECK", player=g.to_act)
    # After auto-next, hand_no should be 2 and current street PREFLOP
    assert g.hand_no == 2 and g.street.value == 0
    # History should have one hand snapshot
    assert len(g.hand_history) == 1


def test_auto_next_hand_after_fold_to_one():
    g = Game(num_players=3, starting_stacks=[30, 30, 30], seed=7, shuffle=False, auto_next_hand=True)
    # P0 bets, P1 folds, P2 folds -> hand ends and should auto-next
    g.append_action("BET 5", player=0)
    g.append_action("FOLD", player=1)
    g.append_action("FOLD", player=2)
    assert g.hand_no == 2 and len(g.hand_history) == 1

def test_batch_append_numpy_actions_and_players():
    games = [Game(2, [10, 10], seed=i, shuffle=False) for i in range(3)]
    actions = np.array(["BET 2", "CHECK", "CHECK"], dtype='<U6')
    players = np.array([0, 0, 0], dtype=np.int64)
    n = batch_append_actions(games, actions, players)
    assert n == 3
    assert games[0].pot == 2
    assert games[1].pot == 0 and games[2].pot == 0

