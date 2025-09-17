import random
import numpy as np
import pytest

try:
    from texasholdllm.cdeck import CDeck, CBatchDeck  # type: ignore
    from texasholdllm.chand import (  # type: ignore
        CPokerHand,
        evaluate_rank_key as c_evaluate_rank_key,
        evaluate_rank_keys_batch as c_evaluate_rank_keys_batch,
        evaluate_holdem_winners_ndarray as c_evaluate_holdem_winners_ndarray,
    )
    CYTHON_AVAILABLE = True
except Exception:
    CYTHON_AVAILABLE = False

from texasholdllm.hand import _evaluate_rank_key_py as py_eval_key


pytestmark = pytest.mark.skipif(
    not CYTHON_AVAILABLE, reason="Cython extensions not compiled"
)


def test_cdeck_draw_and_deal_order():
    d = CDeck(seed=123, shuffle=False)
    assert d.remaining() == 52
    draw = d.draw(4)
    assert draw == [0, 1, 2, 3]
    hands = d.deal(2, 3)
    assert hands == [[4, 6, 8], [5, 7, 9]]


def test_cbatch_decks_shapes_and_order():
    bd = CBatchDeck(3, shuffle=False)
    out = bd.draw_indices(3)
    assert out.shape == (3, 3)
    assert np.array_equal(out[0], np.array([0, 1, 2]))
    hands = bd.deal(2, 2)
    assert hands.shape == (3, 2, 2)
    assert np.array_equal(hands[0], np.array([[3, 5], [4, 6]]))


def test_c_evaluator_parity_with_python_random_hands():
    random.seed(42)
    for _ in range(50):
        hand = random.sample(range(52), 7)
        ck = c_evaluate_rank_key(hand)
        pk = py_eval_key(hand)
        assert ck == pk


def test_c_batch_evaluator_parity_with_python():
    random.seed(7)
    hands = np.array([random.sample(range(52), 7) for _ in range(16)], dtype=np.int64)
    ck = c_evaluate_rank_keys_batch(hands)
    pk = [py_eval_key(list(row)) for row in hands]
    assert ck == pk


def test_c_holdem_winners_ndarray_consistency():
    holes = np.array([
        [0, 13],  # 2C, 2D
        [25, 38],  # AH, AS
        [12, 11],  # AC, KC
    ], dtype=np.int64)
    board = np.array([1, 2, 3, 4, 5], dtype=np.int64)  # 3C..7C
    keys, winners = c_evaluate_holdem_winners_ndarray(holes, board)
    # Compute independently via per-player CPokerHand
    from texasholdllm.chand import CPokerHand  # type: ignore

    b = board.tolist()
    hh = [CPokerHand([*h.tolist(), *b]) for h in holes]
    best = max(hh)
    w2 = [i for i, h in enumerate(hh) if h == best]
    assert winners == w2
    assert keys[winners[0]] == best.rank_key

