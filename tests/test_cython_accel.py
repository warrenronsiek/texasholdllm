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


@pytest.fixture()
def cdeck_unshuffled():
    return CDeck(seed=123, shuffle=False)


def test_cdeck_remaining_is_52(cdeck_unshuffled):
    assert cdeck_unshuffled.remaining() == 52


def test_cdeck_draw4_sequence(cdeck_unshuffled):
    assert cdeck_unshuffled.draw(4) == [0, 1, 2, 3]


def test_cdeck_deal_2x3_after_draw(cdeck_unshuffled):
    _ = cdeck_unshuffled.draw(4)
    assert cdeck_unshuffled.deal(2, 3) == [[4, 6, 8], [5, 7, 9]]


@pytest.fixture()
def cbd3_unshuffled_data():
    bd = CBatchDeck(3, shuffle=False)
    out = bd.draw_indices(3)
    hands = bd.deal(2, 2)
    return out, hands


def test_cbatch_draw_shape(cbd3_unshuffled_data):
    out, _ = cbd3_unshuffled_data
    assert out.shape == (3, 3)


def test_cbatch_first_row_seq(cbd3_unshuffled_data):
    out, _ = cbd3_unshuffled_data
    assert np.array_equal(out[0], np.array([0, 1, 2]))


def test_cbatch_deal_shape(cbd3_unshuffled_data):
    _, hands = cbd3_unshuffled_data
    assert hands.shape == (3, 2, 2)


def test_cbatch_first_deal_expected(cbd3_unshuffled_data):
    _, hands = cbd3_unshuffled_data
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


@pytest.fixture()
def choldem_case():
    holes = np.array([
        [0, 13],
        [25, 38],
        [12, 11],
    ], dtype=np.int64)
    board = np.array([1, 2, 3, 4, 5], dtype=np.int64)
    keys, winners = c_evaluate_holdem_winners_ndarray(holes, board)
    # Compute independently via per-player CPokerHand
    b = board.tolist()
    hh = [CPokerHand([*holes[i].tolist(), *b]) for i in range(holes.shape[0])]
    best = max(hh)
    w2 = [i for i, h in enumerate(hh) if h == best]
    return keys, winners, best


def test_c_holdem_winners_match_manual(choldem_case):
    keys, winners, best = choldem_case
    # winners equals manual
    b_winners = [i for i in range(len(keys)) if keys[i] == best.rank_key]
    assert winners == b_winners


def test_c_holdem_winner_key_matches_best(choldem_case):
    keys, winners, best = choldem_case
    assert keys[winners[0]] == best.rank_key
