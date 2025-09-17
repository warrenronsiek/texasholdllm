import numpy as np
import pytest

from texasholdllm import (
    evaluate_rank_keys_batch,
    evaluate_holdem_winners_ndarray,
    str_to_card,
)


def C(*codes):
    return [str_to_card(c) for c in codes]


@pytest.fixture()
def batch_sf_keys():
    hands = np.array([
        C("AS", "KS", "QS", "JS", "TS", "2C", "3D"),
        C("9H", "8H", "7H", "6H", "5H", "2C", "3D"),
    ], dtype=np.int64)
    return evaluate_rank_keys_batch(hands)


def test_batch_keys_is_list_and_len2(batch_sf_keys):
    keys = batch_sf_keys
    assert isinstance(keys, list) and len(keys) == 2


def test_batch_keys_order(batch_sf_keys):
    keys = batch_sf_keys
    assert keys[0] > keys[1]


def test_batch_rank_keys_with_list_of_lists():
    hands = [
        C("AH", "AD", "AC", "KH", "KD"),  # full house A over K
        C("KH", "KD", "KC", "AH", "AD"),  # full house K over A
    ]
    keys = evaluate_rank_keys_batch(hands)
    assert keys[0] > keys[1]


@pytest.fixture()
def holdem_winners_case():
    holes = np.array([
        C("AH", "7H"),
        C("KH", "QH"),
        C("AS", "AC"),
    ], dtype=np.int64)
    board = np.array(C("2H", "5H", "9H", "QD", "KC"), dtype=np.int64)
    return evaluate_holdem_winners_ndarray(holes, board)


def test_holdem_winner_idx_zero(holdem_winners_case):
    _, winners = holdem_winners_case
    assert winners == [0]


def test_holdem_winner_has_max_key(holdem_winners_case):
    keys, winners = holdem_winners_case
    assert max(keys) == keys[0]
