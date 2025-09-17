import numpy as np

from texasholdllm import BatchPokerDecks, BestBatchDeck


def test_batch_draw_indices_no_shuffle():
    bd = BatchPokerDecks(2, shuffle=False)
    out = bd.draw_indices(3)
    assert out.shape == (2, 3)
    # Both decks should start ordered: 0,1,2
    assert np.array_equal(out, np.array([[0, 1, 2], [0, 1, 2]]))
    # Next draw continues sequence
    out2 = bd.draw_indices(2)
    assert np.array_equal(out2, np.array([[3, 4], [3, 4]]))


def test_batch_deal_round_robin_order():
    bd = BatchPokerDecks(2, shuffle=False)
    hands = bd.deal(num_players=2, cards_each=3)
    assert hands.shape == (2, 2, 3)
    # For each deck: [[0,2,4],[1,3,5]]
    exp = np.array([[[0, 2, 4], [1, 3, 5]], [[0, 2, 4], [1, 3, 5]]])
    assert np.array_equal(hands, exp)


def test_batch_draw_then_deal_unique_per_deck():
    bd = BatchPokerDecks(3, shuffle=False)
    first = bd.draw_indices(5)
    hands = bd.deal(2, 2)
    # Check per deck no overlap
    for i in range(3):
        fset = set(first[i].tolist())
        dset = set(hands[i].reshape(-1).tolist())
        assert fset.isdisjoint(dset)


def test_batch_as_str_shapes():
    bd = BatchPokerDecks(2, shuffle=False)
    d = bd.draw(2, as_str=True)
    assert d.shape == (2, 2)
    assert d[0, 0] == "2C" and d[1, 1] == "3C"
    bd2 = BatchPokerDecks(1, shuffle=False)
    h = bd2.deal(2, 2, as_str=True)
    assert h.shape == (1, 2, 2)
    assert h[0, 0, 0] == "2C" and h[0, 1, 0] == "3C"


def test_bestbatchdeck_instantiation():
    # Should instantiate even if Cython is not built (falls back to Python)
    bd = BestBatchDeck(2, shuffle=False)
    out = bd.draw(2)
    assert out.shape == (2, 2)

