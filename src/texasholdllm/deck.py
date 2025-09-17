from __future__ import annotations

from typing import Iterable, List, Optional, Tuple

import numpy as np


# Suits: Clubs, Diamonds, Hearts, Spades (C, D, H, S)
_SUITS = "CDHS"
# Ranks from 2..A encoded as characters 2-9,T,J,Q,K,A
_RANKS = "23456789TJQKA"


def index_to_rank_suit(idx: int) -> Tuple[str, str]:
    """Convert 0..51 index to (rank_char, suit_char)."""
    if not 0 <= idx < 52:
        raise ValueError("Card index must be in [0, 52)")
    suit = _SUITS[idx // 13]
    rank = _RANKS[idx % 13]
    return rank, suit


def card_to_str(idx: int) -> str:
    """Return a human-friendly card code like 'AS', 'TD', '7H'."""
    r, s = index_to_rank_suit(idx)
    return f"{r}{s}"


class PokerDeck:
    """
    Efficient 52-card deck.

    - Internal representation is a uint8 array of 0..51.
    - Draw is O(1) by advancing a pointer; no reallocation.
    - Uses NumPy RNG for fast shuffles.
    """

    def __init__(
        self,
        seed: Optional[int] = None,
        shuffle: bool = True,
        rng: Optional[np.random.Generator] = None,
    ) -> None:
        self._rng = rng if rng is not None else np.random.default_rng(seed)
        # Full, ordered deck: 0..51
        self._deck = np.arange(52, dtype=np.uint8)
        self._pos = 0
        if shuffle:
            self.shuffle()

    def shuffle(self, seed: Optional[int] = None) -> None:
        """Shuffle the deck and reset the draw pointer."""
        if seed is not None:
            self._rng = np.random.default_rng(seed)
        self._rng.shuffle(self._deck)
        self._pos = 0

    def reset(self) -> None:
        """Restore ordered deck (0..51) and reset the pointer."""
        self._deck[:] = np.arange(52, dtype=np.uint8)
        self._pos = 0

    def remaining(self) -> int:
        return 52 - self._pos

    def __len__(self) -> int:  # remaining cards
        return self.remaining()

    def draw_indices(self, n: int) -> np.ndarray:
        """Draw n cards as indices (0..51)."""
        if n < 0:
            raise ValueError("n must be non-negative")
        if n > self.remaining():
            raise ValueError("Cannot draw more cards than remain in deck")
        start = self._pos
        end = start + n
        self._pos = end
        # Return a view copy to avoid exposing internal buffer beyond pointer
        return self._deck[start:end].copy()

    def draw(self, n: int = 1, as_str: bool = False) -> List[int] | List[str]:
        """Draw n cards; return ints (0..51) or strings like 'AS'."""
        idxs = self.draw_indices(n)
        if not as_str:
            return [int(x) for x in idxs]
        return [card_to_str(int(x)) for x in idxs]

    def deal(
        self, num_players: int, cards_each: int, as_str: bool = False
    ) -> List[List[int]] | List[List[str]]:
        """
        Deal cards in round-robin order.

        Example (ordered deck, 3 players, 2 cards): [[0, 3], [1, 4], [2, 5]]
        """
        if num_players <= 0 or cards_each <= 0:
            raise ValueError("num_players and cards_each must be positive")
        total = num_players * cards_each
        if total > self.remaining():
            raise ValueError("Not enough cards to deal the requested hands")
        idxs = self.draw_indices(total)
        arr = idxs.reshape(cards_each, num_players).T  # (P, K) round-robin
        if as_str:
            return [[card_to_str(int(x)) for x in row] for row in arr]
        return [[int(x) for x in row] for row in arr]


# Optional: prefer Cython-accelerated deck if available
try:  # pragma: no cover - import-time preference logic
    from .cdeck import CDeck as _CDeck  # type: ignore

    class BestDeck(_CDeck):  # type: ignore
        """Alias to the Cython deck when compiled/available."""

        pass

except Exception:  # Fall back to Python/NumPy implementation

    class BestDeck(PokerDeck):
        """Alias to Python deck when Cython is unavailable."""

        pass

# BestBatchDeck alias resolution is placed after BatchPokerDecks definition


def _indices_to_str_array(arr: np.ndarray) -> np.ndarray:
    """Vectorized map of indices (0..51) to string codes ('AS', ...)."""
    ranks = arr % 13
    suits = arr // 13
    rank_chars = np.array(list(_RANKS), dtype="<U1")
    suit_chars = np.array(list(_SUITS), dtype="<U1")
    return rank_chars[ranks] + suit_chars[suits]


class BatchPokerDecks:
    """
    Batch of independent decks for vectorized draw/deal.

    - Maintains shape (N, 52) array and per-deck positions.
    - draw_indices returns (N, k) array of int indices.
    - deal returns (N, P, K) array in round-robin order.
    """

    def __init__(
        self,
        n_decks: int,
        seed: Optional[int] = None,
        shuffle: bool = True,
        rng: Optional[np.random.Generator] = None,
    ) -> None:
        if n_decks <= 0:
            raise ValueError("n_decks must be positive")
        self.n = int(n_decks)
        self._rng = rng if rng is not None else np.random.default_rng(seed)
        self._decks = np.tile(np.arange(52, dtype=np.uint8), (self.n, 1))
        self._pos = np.zeros(self.n, dtype=np.int16)
        if shuffle:
            self.shuffle()

    def shuffle(self, seed: Optional[int] = None) -> None:
        if seed is not None:
            self._rng = np.random.default_rng(seed)
        for i in range(self.n):
            self._rng.shuffle(self._decks[i])
        self._pos.fill(0)

    def reset(self) -> None:
        self._decks[:] = np.arange(52, dtype=np.uint8)
        self._pos.fill(0)

    def remaining(self) -> np.ndarray:
        return 52 - self._pos

    def draw_indices(self, k: int) -> np.ndarray:
        if k < 0:
            raise ValueError("k must be non-negative")
        if np.any(self._pos + k > 52):
            raise ValueError("Cannot draw more cards than remain in at least one deck")
        out = np.empty((self.n, k), dtype=np.uint8)
        for i in range(self.n):
            start = int(self._pos[i])
            end = start + k
            out[i, :] = self._decks[i, start:end]
            self._pos[i] = end
        return out

    def draw(self, k: int = 1, as_str: bool = False):
        idxs = self.draw_indices(k)
        if not as_str:
            return idxs.astype(np.int64)
        return _indices_to_str_array(idxs)

    def deal(self, num_players: int, cards_each: int, as_str: bool = False):
        if num_players <= 0 or cards_each <= 0:
            raise ValueError("num_players and cards_each must be positive")
        total = num_players * cards_each
        idxs = self.draw_indices(total)  # (N, total)
        # reshape to (N, cards_each, players) then transpose -> (N, players, cards_each)
        arr = idxs.reshape(self.n, cards_each, num_players).transpose(0, 2, 1)
        if not as_str:
            return arr.astype(np.int64)
        return _indices_to_str_array(arr)


# Now that BatchPokerDecks is defined, set BestBatchDeck alias
try:  # pragma: no cover
    from .cdeck import CBatchDeck as _CBatchDeck  # type: ignore

    class BestBatchDeck(_CBatchDeck):  # type: ignore
        pass

except Exception:  # pragma: no cover

    class BestBatchDeck(BatchPokerDecks):
        pass
