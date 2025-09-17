import numpy as np
import pytest

from texasholdllm import BestDeck, PokerDeck, card_to_str


# --- Fixtures ---

@pytest.fixture()
def new_deck_seed123():
    return PokerDeck(seed=123, shuffle=True)


@pytest.fixture()
def deck_and_draw5(new_deck_seed123):
    deck = new_deck_seed123
    cards = deck.draw(5)
    return deck, cards


@pytest.fixture()
def empty_deck_seed42():
    d = PokerDeck(seed=42)
    _ = d.draw(52)
    return d


@pytest.fixture()
def ordered_deck_deal_3x2():
    d = PokerDeck(shuffle=False)
    hands = d.deal(num_players=3, cards_each=2)
    return d, hands


@pytest.fixture()
def same_seed_bestdecks():
    return BestDeck(seed=123), BestDeck(seed=123)


@pytest.fixture()
def deck_after_draw_then_deal():
    d = PokerDeck(shuffle=False)
    first = set(d.draw(5))
    hands = d.deal(3, 2)
    dealt = set(x for hand in hands for x in hand)
    return d, first, dealt


# --- Atomic tests ---

def test_new_deck_len_is_52(new_deck_seed123):
    assert len(new_deck_seed123) == 52


def test_draw5_length(deck_and_draw5):
    _, cards = deck_and_draw5
    assert len(cards) == 5


def test_deck_len_after_draw_is_47(deck_and_draw5):
    deck, _ = deck_and_draw5
    assert len(deck) == 47


def test_draw5_unique(deck_and_draw5):
    _, cards = deck_and_draw5
    assert len(set(cards)) == 5


def test_draw5_in_range(deck_and_draw5):
    _, cards = deck_and_draw5
    assert all(0 <= c < 52 for c in cards)


def test_deck_len_zero_after_full_draw(empty_deck_seed42):
    assert len(empty_deck_seed42) == 0


def test_draw_from_empty_raises(empty_deck_seed42):
    with pytest.raises(ValueError):
        empty_deck_seed42.draw(1)


def test_card_to_str_suit_boundary():
    assert card_to_str(0)[1] in "CDHS"


def test_card_to_str_rank_boundary():
    assert card_to_str(51)[0] in "23456789TJQKA"


def test_bestdeck_draws_ten():
    deck = BestDeck(seed=7)
    cards = deck.draw(10)
    assert len(cards) == 10


def test_bestdeck_draws_ints():
    deck = BestDeck(seed=7)
    cards = deck.draw(1)
    assert isinstance(cards[0], int)


def test_deal_round_robin_order_python(ordered_deck_deal_3x2):
    _, hands = ordered_deck_deal_3x2
    assert hands == [[0, 3], [1, 4], [2, 5]]


def test_deal_round_robin_remaining(ordered_deck_deal_3x2):
    d, _ = ordered_deck_deal_3x2
    assert d.remaining() == 52 - 6


def test_deal_round_robin_strings_python():
    deck = PokerDeck(shuffle=False)
    hands = deck.deal(num_players=2, cards_each=3, as_str=True)
    # 0..5 -> 0=2C,1=3C,2=4C,3=5C,4=6C,5=7C; round-robin => [[0,2,4],[1,3,5]]
    assert hands == [["2C", "4C", "6C"], ["3C", "5C", "7C"]]


def test_deal_not_enough_cards_error():
    deck = PokerDeck(shuffle=False)
    with pytest.raises(ValueError):
        deck.deal(num_players=10, cards_each=6)


@pytest.mark.parametrize("p,k", [(0, 2), (2, 0), (-1, 1), (1, -2)])
def test_deal_invalid_args(p, k):
    deck = PokerDeck()
    with pytest.raises(ValueError):
        deck.deal(p, k)


def test_bestdeck_same_seed_deal_equal(same_seed_bestdecks):
    d1, d2 = same_seed_bestdecks
    assert d1.deal(5, 2) == d2.deal(5, 2)


def test_bestdeck_same_seed_draw_equal(same_seed_bestdecks):
    d1, d2 = same_seed_bestdecks
    assert d1.draw(10) == d2.draw(10)


def test_draw_then_deal_no_overlap(deck_after_draw_then_deal):
    _, first, dealt = deck_after_draw_then_deal
    assert first.isdisjoint(dealt)


def test_draw_then_deal_remaining(deck_after_draw_then_deal):
    d, _, _ = deck_after_draw_then_deal
    assert d.remaining() == 52 - 5 - 6
