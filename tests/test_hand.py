import pytest

from texasholdllm import PokerHand, evaluate_holdem, str_to_card


def H(*codes):
    return [str_to_card(c) for c in codes]


@pytest.fixture()
def sf_and_quads():
    sf = PokerHand.from_cards(H("AS", "KS", "QS", "JS", "TS", "3D", "7C"))
    quads = PokerHand.from_cards(H("9H", "9S", "9D", "9C", "QH", "JD", "2C"))
    return sf, quads


def test_straight_flush_beats_quads(sf_and_quads):
    sf, quads = sf_and_quads
    assert sf > quads


def test_straight_flush_category_name(sf_and_quads):
    sf, _ = sf_and_quads
    assert sf.category_name() == "Straight Flush"


@pytest.fixture()
def fh_compare():
    board = H("AH", "AD", "KS", "KD", "2C")
    a = PokerHand.from_cards(H("AS", "3H") + board)
    b = PokerHand.from_cards(H("KH", "3D") + board)
    return a, b


def test_full_house_tiebreaker_on_trips(fh_compare):
    a, b = fh_compare
    assert a > b


def test_full_house_category_name(fh_compare):
    a, _ = fh_compare
    assert a.category_name() == "Full House"


@pytest.fixture()
def flush_compare():
    board = H("2H", "5H", "9H", "QD", "KC")
    a = PokerHand.from_cards(H("AH", "7H") + board)
    b = PokerHand.from_cards(H("KH", "QH") + board)
    return a, b


def test_flush_kickers_decide(flush_compare):
    a, b = flush_compare
    assert a > b


def test_flush_category_name(flush_compare):
    a, _ = flush_compare
    assert a.category_name() == "Flush"


@pytest.fixture()
def wheel_and_six():
    wheel = PokerHand.from_cards(H("AS", "2D", "3C", "4H", "5S", "KD", "QC"))
    six_high = PokerHand.from_cards(H("2S", "3D", "4C", "5H", "6S", "TD", "9C"))
    return wheel, six_high


def test_six_high_beats_wheel(wheel_and_six):
    wheel, six_high = wheel_and_six
    assert six_high > wheel


def test_wheel_describe_mentions_straight(wheel_and_six):
    wheel, _ = wheel_and_six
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


@pytest.fixture()
def holdem_eval_case():
    board = [*H("2H", "5H", "9H", "QD", "KC")]
    holes = [H("AH", "7H"), H("KH", "QH"), H("AS", "AC")]
    return evaluate_holdem(holes, board)


def test_holdem_winner_is_index_zero(holdem_eval_case):
    _, winners = holdem_eval_case
    assert winners == [0]


def test_holdem_winner_category(holdem_eval_case):
    hands, winners = holdem_eval_case
    assert hands[winners[0]].category_name() == "Flush"
