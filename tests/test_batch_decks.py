import numpy as np
import pytest

from texasholdllm import BatchPokerDecks, BestBatchDeck


@pytest.fixture()
def bd2_draws():
    bd = BatchPokerDecks(2, shuffle=False)
    out = bd.draw_indices(3)
    out2 = bd.draw_indices(2)
    return out, out2


def test_batch_draw_shape_bd2(bd2_draws):
    out, _ = bd2_draws
    assert out.shape == (2, 3)


def test_batch_draw_first_three_equal_bd2(bd2_draws):
    out, _ = bd2_draws
    assert np.array_equal(out, np.array([[0, 1, 2], [0, 1, 2]]))


def test_batch_next_draw_continues_sequence_bd2(bd2_draws):
    _, out2 = bd2_draws
    assert np.array_equal(out2, np.array([[3, 4], [3, 4]]))


@pytest.fixture()
def bd2_deal_2x3():
    bd = BatchPokerDecks(2, shuffle=False)
    return bd.deal(num_players=2, cards_each=3)


def test_batch_deal_shape_bd2(bd2_deal_2x3):
    hands = bd2_deal_2x3
    assert hands.shape == (2, 2, 3)


def test_batch_deal_order_bd2(bd2_deal_2x3):
    hands = bd2_deal_2x3
    exp = np.array([[[0, 2, 4], [1, 3, 5]], [[0, 2, 4], [1, 3, 5]]])
    assert np.array_equal(hands, exp)


@pytest.fixture()
def bd3_first_and_hands():
    bd = BatchPokerDecks(3, shuffle=False)
    first = bd.draw_indices(5)
    hands = bd.deal(2, 2)
    return first, hands


def test_batch_draw_then_deal_unique_per_deck(bd3_first_and_hands):
    first, hands = bd3_first_and_hands
    for i in range(3):
        fset = set(first[i].tolist())
        dset = set(hands[i].reshape(-1).tolist())
        assert fset.isdisjoint(dset)


@pytest.fixture()
def bd2_draw_as_str():
    bd = BatchPokerDecks(2, shuffle=False)
    return bd.draw(2, as_str=True)


def test_batch_draw_as_str_shape(bd2_draw_as_str):
    d = bd2_draw_as_str
    assert d.shape == (2, 2)


def test_batch_draw_as_str_values(bd2_draw_as_str):
    d = bd2_draw_as_str
    assert d[0, 0] == "2C" and d[1, 1] == "3C"


@pytest.fixture()
def bd1_deal_as_str():
    bd = BatchPokerDecks(1, shuffle=False)
    return bd.deal(2, 2, as_str=True)


def test_batch_deal_as_str_shape(bd1_deal_as_str):
    h = bd1_deal_as_str
    assert h.shape == (1, 2, 2)


def test_batch_deal_as_str_values(bd1_deal_as_str):
    h = bd1_deal_as_str
    assert h[0, 0, 0] == "2C" and h[0, 1, 0] == "3C"


def test_bestbatchdeck_instantiation():
    # Should instantiate even if Cython is not built (falls back to Python)
    bd = BestBatchDeck(2, shuffle=False)
    out = bd.draw(2)
    assert out.shape == (2, 2)
