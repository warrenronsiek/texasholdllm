import importlib

import numpy as np

from src.texasholdllm import BestDeck, PokerDeck, card_to_str


def test_python_deck_basic_draw():
    deck = PokerDeck(seed=123, shuffle=True)
    assert len(deck) == 52
    cards = deck.draw(5)
    assert len(cards) == 5
    assert len(deck) == 47
    assert len(set(cards)) == 5
    assert all(0 <= c < 52 for c in cards)


def test_python_deck_exhaustion():
    deck = PokerDeck(seed=42)
    _ = deck.draw(52)
    assert len(deck) == 0
    try:
        deck.draw(1)
        assert False, "Expected ValueError when drawing from empty deck"
    except ValueError:
        pass


def test_card_to_str_shape():
    # Boundary checks
    assert card_to_str(0)[1] in "CDHS"
    assert card_to_str(51)[0] in "23456789TJQKA"


def test_bestdeck_available_and_draws():
    deck = BestDeck(seed=7)
    cards = deck.draw(10)
    assert len(cards) == 10
    if isinstance(deck, PokerDeck):
        # Pure Python path
        assert isinstance(cards[0], int)
    else:
        # Cython path
        assert isinstance(cards[0], int)


def test_deal_round_robin_order_python():
    # Ordered deck ensures deterministic order without shuffle
    deck = PokerDeck(shuffle=False)
    hands = deck.deal(num_players=3, cards_each=2)
    assert hands == [[0, 3], [1, 4], [2, 5]]
    assert deck.remaining() == 52 - 6


def test_deal_round_robin_strings_python():
    deck = PokerDeck(shuffle=False)
    hands = deck.deal(num_players=2, cards_each=3, as_str=True)
    # 0..5 -> 0=2C,1=3C,2=4C,3=5C,4=6C,5=7C; round-robin => [[0,2,4],[1,3,5]]
    assert hands == [["2C", "4C", "6C"], ["3C", "5C", "7C"]]


def test_deal_not_enough_cards_error():
    deck = PokerDeck(shuffle=False)
    try:
        deck.deal(num_players=10, cards_each=6)
        assert False, "Expected ValueError for insufficient cards"
    except ValueError:
        pass


def test_deal_invalid_args():
    deck = PokerDeck()
    for p, k in [(0, 2), (2, 0), (-1, 1), (1, -2)]:
        try:
            deck.deal(p, k)
            assert False, "Expected ValueError for non-positive args"
        except ValueError:
            pass


def test_bestdeck_determinism_on_same_seed():
    d1 = BestDeck(seed=123)
    d2 = BestDeck(seed=123)
    h1 = d1.deal(5, 2)
    h2 = d2.deal(5, 2)
    assert h1 == h2
    r1 = d1.draw(10)
    r2 = d2.draw(10)
    assert r1 == r2


def test_draw_then_deal_unique_cards():
    deck = PokerDeck(shuffle=False)
    first = set(deck.draw(5))
    hands = deck.deal(3, 2)
    dealt = set(x for hand in hands for x in hand)
    assert first.isdisjoint(dealt)
    assert deck.remaining() == 52 - 5 - 6
