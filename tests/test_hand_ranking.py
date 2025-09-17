import pytest

from texasholdllm import PokerHand, str_to_card


def H(*codes):
    return [str_to_card(c) for c in codes]


# --- Straight Flush comparisons ---

def test_straight_flush_high_card_ordering():
    sf_ace = PokerHand.from_cards(H("AH", "KH", "QH", "JH", "TH", "2C", "3D"))
    sf_nine = PokerHand.from_cards(H("9S", "8S", "7S", "6S", "5S", "AC", "KD"))
    assert sf_ace > sf_nine


def test_straight_flush_equal_same_high_ignore_suit():
    a = PokerHand.from_cards(H("AH", "KH", "QH", "JH", "TH", "2C", "3D"))
    b = PokerHand.from_cards(H("AS", "KS", "QS", "JS", "TS", "2D", "3C"))
    assert a == b


def test_straight_flush_wheel_lower_than_six_high():
    sf_six = PokerHand.from_cards(H("6D", "5D", "4D", "3D", "2D", "AH", "KS"))
    sf_wheel = PokerHand.from_cards(H("5C", "4C", "3C", "2C", "AC", "7D", "8H"))
    assert sf_six > sf_wheel


# --- Four of a Kind ---

@pytest.fixture()
def quads_samples():
    quads_t = PokerHand.from_cards(H("TH", "TS", "TD", "TC", "2H", "3D", "4C"))
    quads_9 = PokerHand.from_cards(H("9H", "9S", "9D", "9C", "2H", "3D", "4C"))
    quads_9_A = PokerHand.from_cards(H("9H", "9S", "9D", "9C", "AH", "3D", "2C"))
    quads_9_K = PokerHand.from_cards(H("9H", "9S", "9D", "9C", "KH", "3D", "2C"))
    return quads_t, quads_9, quads_9_A, quads_9_K


def test_quads_t_beats_quads9(quads_samples):
    quads_t, quads_9, _, _ = quads_samples
    assert quads_t > quads_9


def test_quads9_A_beats_quads9_K(quads_samples):
    _, _, quads_9_A, quads_9_K = quads_samples
    assert quads_9_A > quads_9_K


# --- Full House ---

def test_full_house_pair_tiebreak_when_trips_equal():
    fh_q = PokerHand.from_cards(H("AH", "AD", "AC", "QH", "QD", "2C", "3D"))
    fh_j = PokerHand.from_cards(H("AH", "AD", "AC", "JH", "JD", "2C", "3D"))
    assert fh_q > fh_j


def test_full_house_prefers_higher_trips_over_other_full_house():
    a = PokerHand.from_cards(H("AH", "AD", "AC", "KH", "KD", "2C", "3D"))  # Aces full of Kings
    b = PokerHand.from_cards(H("KH", "KD", "KC", "AH", "AD", "2C", "3D"))  # Kings full of Aces
    assert a > b


# --- Flush ---

def test_flush_top_five_selection_and_ordering():
    a = PokerHand.from_cards(H("AH", "QH", "9H", "7H", "4H", "2D", "3C"))  # A-high flush
    b = PokerHand.from_cards(H("KH", "QH", "9H", "7H", "4H", "2D", "3C"))  # K-high flush
    assert a > b


def test_equal_flush_when_same_top_five():
    a = PokerHand.from_cards(H("AH", "QH", "9H", "7H", "4H", "2D", "3C"))
    b = PokerHand.from_cards(H("AH", "QH", "9H", "7H", "4H", "5C", "6D"))
    assert a == b


# --- Straight ---

def test_straight_high_card_ordering():
    st_ten = PokerHand.from_cards(H("TC", "9D", "8H", "7S", "6C", "AS", "KD"))  # T-high straight
    st_nine = PokerHand.from_cards(H("9C", "8D", "7H", "6S", "5C", "AS", "KD"))  # 9-high straight
    assert st_ten > st_nine


def test_equal_straight_same_high_different_suits():
    a = PokerHand.from_cards(H("TC", "9D", "8H", "7S", "6C", "2D", "3C"))
    b = PokerHand.from_cards(H("TS", "9C", "8D", "7H", "6S", "2C", "3D"))
    assert a == b


# --- Three of a Kind ---

def test_trips_then_kickers():
    trips_AK = PokerHand.from_cards(H("TH", "TS", "TD", "AH", "KC", "2C", "3D"))
    trips_AQ = PokerHand.from_cards(H("TH", "TS", "TD", "AH", "QC", "2C", "3D"))
    assert trips_AK > trips_AQ


# --- Two Pair ---

def test_two_pair_high_pair_first_then_low_then_kicker():
    # Three-pair board situation: best two pairs chosen with highest kicker
    a = PokerHand.from_cards(H("AH", "AD", "KH", "KD", "QH", "QS", "2C"))  # AA,KK with Q kicker
    b = PokerHand.from_cards(H("AH", "AD", "QH", "QS", "KH", "7S", "2C"))  # AA,QQ with K kicker
    assert a > b


# --- One Pair ---

def test_one_pair_kicker_sequence():
    pair_A_KQJ = PokerHand.from_cards(H("AH", "AD", "KH", "QH", "JH", "2C", "3D"))
    pair_A_KQT = PokerHand.from_cards(H("AH", "AD", "KH", "QH", "TH", "2C", "3D"))
    assert pair_A_KQJ > pair_A_KQT


# --- High Card ---

def test_high_card_lexicographic():
    hc1 = PokerHand.from_cards(H("AH", "KD", "9C", "5S", "3H"))
    hc2 = PokerHand.from_cards(H("AH", "KD", "9C", "5S", "2H"))
    assert hc1 > hc2


# --- Category precedence sanity (representatives) ---

def test_category_precedence():
    sf = PokerHand.from_cards(H("9S", "8S", "7S", "6S", "5S"))
    quads = PokerHand.from_cards(H("9H", "9S", "9D", "9C", "AH"))
    fh = PokerHand.from_cards(H("AH", "AD", "AC", "KH", "KD"))
    fl = PokerHand.from_cards(H("AH", "QH", "9H", "7H", "4H"))
    st = PokerHand.from_cards(H("9C", "8D", "7H", "6S", "5C"))
    trips = PokerHand.from_cards(H("TH", "TS", "TD", "AH", "KC"))
    tp = PokerHand.from_cards(H("AH", "AD", "KH", "KD", "2C"))
    op = PokerHand.from_cards(H("AH", "AD", "KH", "QC", "2C"))
    hc = PokerHand.from_cards(H("AH", "KD", "9C", "5S", "3H"))
    assert sf > quads > fh > fl > st > trips > tp > op > hc
