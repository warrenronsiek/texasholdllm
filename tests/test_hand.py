import pytest

from texasholdllm import PokerHand, evaluate_holdem, str_to_card


def H(*codes):
    return [str_to_card(c) for c in codes]


def test_straight_flush_beats_quads():
    sf = PokerHand.from_cards(H("AS", "KS", "QS", "JS", "TS", "3D", "7C"))
    quads = PokerHand.from_cards(H("9H", "9S", "9D", "9C", "QH", "JD", "2C"))
    assert sf > quads
    assert sf.category_name() == "Straight Flush"


def test_full_house_tiebreaker_on_trips():
    # Player A: Aces full of Kings, Player B: Kings full of Aces
    board = H("AH", "AD", "KS", "KD", "2C")
    a = PokerHand.from_cards(H("AS", "3H") + board)
    b = PokerHand.from_cards(H("KH", "3D") + board)
    assert a > b
    assert a.category_name() == "Full House"


def test_flush_kickers_decide():
    # Both make a heart flush; A has Ace-high, B has King-high
    board = H("2H", "5H", "9H", "QD", "KC")
    a = PokerHand.from_cards(H("AH", "7H") + board)
    b = PokerHand.from_cards(H("KH", "QH") + board)
    assert a > b
    assert a.category_name() == "Flush"


def test_straight_low_ace():
    wheel = PokerHand.from_cards(H("AS", "2D", "3C", "4H", "5S", "KD", "QC"))
    six_high = PokerHand.from_cards(H("2S", "3D", "4C", "5H", "6S", "TD", "9C"))
    assert six_high > wheel
    assert "Straight" in wheel.describe()


def test_two_pair_kicker():
    a = PokerHand.from_cards(H("AH", "AD", "KH", "KD", "QH", "7C", "2D"))  # kick Q
    b = PokerHand.from_cards(H("AH", "AD", "KH", "KD", "JH", "7S", "2C"))  # kick J
    assert a > b


def test_board_tie_royal_flush():
    board = H("AH", "KH", "QH", "JH", "TH")
    a = PokerHand.from_cards(H("2C", "3D") + board)
    b = PokerHand.from_cards(H("4S", "5C") + board)
    assert a == b


def test_evaluate_holdem_winner_indices():
    board = [*H("2H", "5H", "9H", "QD", "KC")]
    holes = [H("AH", "7H"), H("KH", "QH"), H("AS", "AC")]  # P0 flush A-high wins over P1; P2 pair A only
    hands, winners = evaluate_holdem(holes, board)
    assert winners == [0]
    assert hands[winners[0]].category_name() == "Flush"
