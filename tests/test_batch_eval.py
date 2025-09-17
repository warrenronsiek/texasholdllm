import numpy as np

from texasholdllm import (
    evaluate_rank_keys_batch,
    evaluate_holdem_winners_ndarray,
    str_to_card,
)


def C(*codes):
    return [str_to_card(c) for c in codes]


def test_batch_rank_keys_with_numpy_array():
    # Two 7-card hands: SF A-high vs SF 9-high
    hands = np.array([
        C("AS", "KS", "QS", "JS", "TS", "2C", "3D"),
        C("9H", "8H", "7H", "6H", "5H", "2C", "3D"),
    ], dtype=np.int64)
    keys = evaluate_rank_keys_batch(hands)
    assert isinstance(keys, list) and len(keys) == 2
    assert keys[0] > keys[1]


def test_batch_rank_keys_with_list_of_lists():
    hands = [
        C("AH", "AD", "AC", "KH", "KD"),  # full house A over K
        C("KH", "KD", "KC", "AH", "AD"),  # full house K over A
    ]
    keys = evaluate_rank_keys_batch(hands)
    assert keys[0] > keys[1]


def test_holdem_winners_ndarray_many_players():
    holes = np.array([
        C("AH", "7H"),  # flush A-high on board
        C("KH", "QH"),  # flush K-high on board
        C("AS", "AC"),  # pair A only
    ], dtype=np.int64)
    board = np.array(C("2H", "5H", "9H", "QD", "KC"), dtype=np.int64)
    keys, winners = evaluate_holdem_winners_ndarray(holes, board)
    assert winners == [0]
    assert max(keys) == keys[0]

