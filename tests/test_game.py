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


@pytest.fixture()
def flow_game_serialized_pov1(preflop_bet_call_fold):
    g = preflop_bet_call_fold
    g.append_action("CHECK", player=0)
    g.append_action("BET 20", player=1)
    g.append_action("CALL", player=0)
    g.append_action("CHECK")
    g.append_action("CHECK")
    g.append_action("CHECK")
    g.append_action("CHECK")
    s = norm(g.serialize(pov=1))
    return s


def test_serialization_contains_hole(flow_game_serialized_pov1):
    assert "HOLE:" in flow_game_serialized_pov1


def test_serialization_contains_preflop_tokens(flow_game_serialized_pov1):
    s = flow_game_serialized_pov1
    assert "PREFLOP:" in s and "P0:BET10" in s and "P1:CALL10" in s and "P2:FOLD" in s


def test_serialization_contains_flop_tokens(flow_game_serialized_pov1):
    s = flow_game_serialized_pov1
    assert "FLOP:" in s and "FLOP-ACTIONS:" in s and "P0:CHECK" in s and "P1:BET20" in s and "P0:CALL20" in s


def test_serialization_contains_stack_and_positions(flow_game_serialized_pov1):
    s = flow_game_serialized_pov1
    assert "STACKS:" in s and "BTN:" in s and "SB:" in s and "BB:" in s


def test_serialization_contains_result_not_to_act(flow_game_serialized_pov1):
    s = flow_game_serialized_pov1
    assert "RESULT:" in s and "TO_ACT:" not in s


@pytest.fixture()
def game2_50_seed2_midhand():
    g = Game(num_players=2, starting_stacks=[50, 50], seed=2, shuffle=False)
    g.append_action("CHECK", player=0)
    g.append_action("BET 5", player=1)
    return g


def test_serialize_mid_hand_has_to_act(game2_50_seed2_midhand):
    mid = game2_50_seed2_midhand.serialize(pov=0)
    assert "TO_ACT: P0" in mid or "TO_ACT: P1" in mid


def test_serialize_mid_hand_no_result(game2_50_seed2_midhand):
    mid = game2_50_seed2_midhand.serialize(pov=0)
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


def test_multi_hand_serialization_includes_hand1(three_player_session_after_hand1):
    s1 = three_player_session_after_hand1.serialize(pov=0)
    assert "HAND 1" in s1


def test_multi_hand_serialization_includes_showdown(three_player_session_after_hand1):
    s1 = three_player_session_after_hand1.serialize(pov=0)
    assert "SHOWDOWN:" in s1


@pytest.fixture()
def session_after_next_hand(three_player_session_after_hand1):
    g = three_player_session_after_hand1
    g.next_hand()
    return g.serialize(pov=0)


def test_multi_hand_serialization_has_two_hands(session_after_next_hand):
    s2 = session_after_next_hand
    assert "HAND 1" in s2 and "HAND 2" in s2


def test_multi_hand_serialization_rotated_button(session_after_next_hand):
    s2 = session_after_next_hand
    assert "BTN: P1" in s2


def test_multi_hand_serialization_chips_start_counts(session_after_next_hand):
    s2 = session_after_next_hand
    assert s2.count("CHIPS_START:") >= 2

@pytest.fixture()
def game2_100_seed3():
    return Game(num_players=2, starting_stacks=[100, 100], seed=3, shuffle=False)


@pytest.fixture()
def game2_100_seed3_after_bet(game2_100_seed3):
    g = game2_100_seed3
    g.append_action("BET 10")
    return g


def test_after_bet10_pot(game2_100_seed3_after_bet):
    assert game2_100_seed3_after_bet.pot == 10


def test_after_bet10_stacks(game2_100_seed3_after_bet):
    assert game2_100_seed3_after_bet.stacks == [90, 100]


@pytest.fixture()
def game2_100_seed3_after_call(game2_100_seed3_after_bet):
    g = game2_100_seed3_after_bet
    g.append_action("CALL")
    return g


def test_after_bet10_call_pot(game2_100_seed3_after_call):
    assert game2_100_seed3_after_call.pot == 20


def test_after_bet10_call_stacks(game2_100_seed3_after_call):
    assert game2_100_seed3_after_call.stacks == [90, 90]


@pytest.fixture()
def game2_100_seed3_after_flop_raise(game2_100_seed3_after_call):
    g = game2_100_seed3_after_call
    g.next_street()
    g.append_action("CHECK")
    g.append_action("BET 15")
    g.append_action("RAISE 10")
    g.append_action("CALL")
    return g


def test_after_flop_raise_pot(game2_100_seed3_after_flop_raise):
    assert game2_100_seed3_after_flop_raise.pot == 70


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


def test_serialize_shows_positions(blinds_showdown_game):
    s = blinds_showdown_game.serialize(pov=0)
    assert "BTN: P1" in s and "SB: P2" in s and "BB: P0" in s


def test_serialize_shows_blinds_line(blinds_showdown_game):
    s = blinds_showdown_game.serialize(pov=0)
    assert "BLINDS: SB=1 BB=2" in s


def test_serialize_shows_showdown_cards(blinds_showdown_game):
    s = blinds_showdown_game.serialize(pov=0)
    assert "SHOWDOWN:" in s


@pytest.fixture()
def auto_next_after_showdown_game():
    g = Game(num_players=2, starting_stacks=[50, 50], seed=6, shuffle=False, auto_next_hand=True)
    for _ in range(4):
        g.append_action("CHECK", player=g.to_act)
        g.append_action("CHECK", player=g.to_act)
    return g


def test_auto_next_hand_triggers_hand2(auto_next_after_showdown_game):
    g = auto_next_after_showdown_game
    assert g.hand_no == 2 and g.street.value == 0


def test_auto_next_hand_history_snapshot(auto_next_after_showdown_game):
    g = auto_next_after_showdown_game
    assert len(g.hand_history) == 1


def test_auto_next_hand_after_fold_to_one():
    g = Game(num_players=3, starting_stacks=[30, 30, 30], seed=7, shuffle=False, auto_next_hand=True)
    # P0 bets, P1 folds, P2 folds -> hand ends and should auto-next
    g.append_action("BET 5", player=0)
    g.append_action("FOLD", player=1)
    g.append_action("FOLD", player=2)
    assert g.hand_no == 2 and len(g.hand_history) == 1

@pytest.fixture()
def batch_numpy_actions_result():
    games = [Game(2, [10, 10], seed=i, shuffle=False) for i in range(3)]
    actions = np.array(["BET 2", "CHECK", "CHECK"], dtype='<U6')
    players = np.array([0, 0, 0], dtype=np.int64)
    n = batch_append_actions(games, actions, players)
    return games, n


def test_batch_numpy_actions_returns_count(batch_numpy_actions_result):
    _, n = batch_numpy_actions_result
    assert n == 3


def test_batch_numpy_actions_effects(batch_numpy_actions_result):
    games, _ = batch_numpy_actions_result
    assert games[0].pot == 2 and games[1].pot == 0 and games[2].pot == 0
