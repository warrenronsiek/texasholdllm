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
