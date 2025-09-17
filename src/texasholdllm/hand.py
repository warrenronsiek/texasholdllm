from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, List, Sequence, Tuple

from .deck import card_to_str, index_to_rank_suit

_RANKS = "23456789TJQKA"
_SUITS = "CDHS"


def _rank_value(rank_char: str) -> int:
    return _RANKS.index(rank_char) + 2  # 2..14


def str_to_card(code: str) -> int:
    """Convert 'AS' to 51-style index following deck mapping.

    Index: suit_index*13 + rank_index, suits C(0)D(1)H(2)S(3), ranks 2..A => 0..12
    """
    s = code.strip().upper()
    if len(s) != 2 or s[0] not in _RANKS or s[1] not in _SUITS:
        raise ValueError(f"Invalid card code: {code!r}")
    r_idx = _RANKS.index(s[0])
    su_idx = _SUITS.index(s[1])
    return su_idx * 13 + r_idx


def _find_straight_high(ranks_set: set[int]) -> int | None:
    local = set(ranks_set)
    if 14 in local:  # wheel support
        local.add(1)
    for high in range(14, 4, -1):
        need = {high - i for i in range(5)}
        if need.issubset(local):
            return high
    return None


@dataclass(frozen=True)
class PokerHand:
    """Evaluate and compare poker hands (5-7 cards).

    - Accepts indices 0..51 or codes like 'AS'.
    - Computes category and tie-breakers; supports ordering comparisons.
    - Categories (strongest to weakest):
      8 SF, 7 4K, 6 FH, 5 FL, 4 ST, 3 3K, 2 2P, 1 1P, 0 HC
    """

    cards: Tuple[int, ...]
    rank_key: Tuple[int, ...]

    @staticmethod
    def from_cards(cards: Sequence[int | str]) -> "PokerHand":
        idxs = []
        for c in cards:
            if isinstance(c, int):
                idxs.append(c)
            else:
                idxs.append(str_to_card(c))
        rk = _evaluate_rank_key(idxs)
        return PokerHand(tuple(int(x) for x in idxs), rk)

    # Python automatically uses rank_key for comparisons via these methods
    def __lt__(self, other: "PokerHand") -> bool:  # type: ignore[override]
        return self.rank_key < other.rank_key

    def __eq__(self, other: object) -> bool:  # type: ignore[override]
        if not isinstance(other, PokerHand):
            return False
        return self.rank_key == other.rank_key

    def category_name(self) -> str:
        cat = self.rank_key[0]
        return {
            8: "Straight Flush",
            7: "Four of a Kind",
            6: "Full House",
            5: "Flush",
            4: "Straight",
            3: "Three of a Kind",
            2: "Two Pair",
            1: "One Pair",
            0: "High Card",
        }[cat]

    def describe(self) -> str:
        r = self.rank_key
        cat = self.category_name()
        # Provide succinct, rank-focused description
        if r[0] in (8, 4):  # straights
            high = r[1]
            name = _RANKS[high - 2] if high >= 2 else "?"
            if high == 5:
                return f"{cat} (5-high)"
            return f"{cat} ({name}-high)"
        elif r[0] == 7:
            return f"{cat} ({_RANKS[r[1]-2]}s with {_RANKS[r[2]-2]} kicker)"
        elif r[0] == 6:
            return f"{cat} ({_RANKS[r[1]-2]}s full of {_RANKS[r[2]-2]}s)"
        elif r[0] == 5:
            top = ",".join(_RANKS[x - 2] for x in r[1:6])
            return f"{cat} ({top})"
        elif r[0] == 3:
            return f"{cat} ({_RANKS[r[1]-2]}s)"
        elif r[0] == 2:
            return f"{cat} ({_RANKS[r[1]-2]}s & {_RANKS[r[2]-2]}s)"
        elif r[0] == 1:
            return f"{cat} ({_RANKS[r[1]-2]}s)"
        else:
            top = ",".join(_RANKS[x - 2] for x in r[1:6])
            return f"{cat} ({top})"


def _evaluate_rank_key_py(cards: Sequence[int]) -> Tuple[int, ...]:
    if not (5 <= len(cards) <= 7):
        raise ValueError("PokerHand requires 5 to 7 cards")
    # Build ranks and suits
    ranks: List[int] = []
    suits: List[int] = []
    for idx in cards:
        rch, sch = index_to_rank_suit(idx)
        ranks.append(_rank_value(rch))
        suits.append(_SUITS.index(sch))

    # Count ranks and suits
    rank_count = [0] * 15  # 0 unused, 2..14 used
    suit_count = [0] * 4
    for rv in ranks:
        rank_count[rv] += 1
    for s in suits:
        suit_count[s] += 1

    unique_ranks_desc = sorted({*ranks}, reverse=True)

    # Flush / Straight Flush
    flush_suit = max(range(4), key=lambda s: suit_count[s]) if max(suit_count) >= 5 else None
    if flush_suit is not None:
        flush_ranks = sorted((r for r, s in zip(ranks, suits) if s == flush_suit), reverse=True)
        fr_unique = sorted({*flush_ranks}, reverse=True)
        sf_high = _find_straight_high(set(fr_unique))
        if sf_high is not None:
            return (8, sf_high)
        # Best five-card flush tiebreakers
        top5 = fr_unique[:5]
        while len(top5) < 5:
            top5.append(0)
        return (5, *top5)

    # Four of a kind
    quads = [r for r in range(14, 1, -1) if rank_count[r] == 4]
    if quads:
        q = quads[0]
        kicker = max(r for r in unique_ranks_desc if r != q)
        return (7, q, kicker)

    # Full house
    trips = [r for r in range(14, 1, -1) if rank_count[r] >= 3]
    pairs = [r for r in range(14, 1, -1) if rank_count[r] >= 2]
    if trips:
        t = trips[0]
        # Pair can be another trips or any pair excluding t
        pair_candidates = [r for r in pairs if r != t]
        if len(trips) >= 2:
            pair_candidates.append(trips[1])
        if pair_candidates:
            p = max(pair_candidates)
            return (6, t, p)

    # Straight
    st_high = _find_straight_high(set(unique_ranks_desc))
    if st_high is not None:
        return (4, st_high)

    # Three of a kind
    if trips:
        t = trips[0]
        kickers = [r for r in unique_ranks_desc if r != t][:2]
        while len(kickers) < 2:
            kickers.append(0)
        return (3, t, *kickers)

    # Two pair
    two_pairs = [r for r in pairs]
    if len(two_pairs) >= 2:
        hp, lp = two_pairs[0], two_pairs[1]
        kicker = next((r for r in unique_ranks_desc if r != hp and r != lp), 0)
        return (2, hp, lp, kicker)

    # One pair
    if len(pairs) == 1:
        p = pairs[0]
        kickers = [r for r in unique_ranks_desc if r != p][:3]
        while len(kickers) < 3:
            kickers.append(0)
        return (1, p, *kickers)

    # High card
    top5 = unique_ranks_desc[:5]
    while len(top5) < 5:
        top5.append(0)
    return (0, *top5)


def evaluate_holdem(hole_cards: Sequence[Sequence[int | str]], board: Sequence[int | str]) -> Tuple[List[PokerHand], List[int]]:
    """Evaluate Hold'em hands and return all hands plus winner indices.

    - hole_cards: list of per-player 2-card sequences (int or 'AS' form)
    - board: 5-card sequence (int or 'AS' form)
    """
    b_idx = [c if isinstance(c, int) else str_to_card(c) for c in board]
    hands: List[PokerHand] = []
    for hc in hole_cards:
        h_idx = [c if isinstance(c, int) else str_to_card(c) for c in hc]
        ph = PokerHand.from_cards([*h_idx, *b_idx])
        hands.append(ph)
    best = max(hands)
    winners = [i for i, h in enumerate(hands) if h == best]
    return hands, winners

# Prefer Cython-accelerated evaluator when available
try:  # pragma: no cover - import-time optimization selection
    from .chand import evaluate_rank_key as _evaluate_rank_key  # type: ignore
    from .chand import CPokerHand as BestPokerHand  # type: ignore
    from .chand import evaluate_holdem_fast as _evaluate_holdem_fast  # type: ignore
    from .chand import evaluate_rank_keys_batch as _evaluate_rank_keys_batch  # type: ignore
    from .chand import evaluate_holdem_winners_ndarray as _evaluate_holdem_winners_ndarray  # type: ignore

    def evaluate_holdem(
        hole_cards: Sequence[Sequence[int | str]],
        board: Sequence[int | str],
    ) -> Tuple[List["PokerHand"], List[int]]:  # type: ignore
        # We can use the fast path and return CPokerHand instances (BestPokerHand)
        hands, winners = _evaluate_holdem_fast(hole_cards, board)
        return hands, winners  # type: ignore

    def evaluate_rank_keys_batch(cards_batch: Sequence[Sequence[int | str]]):  # type: ignore
        return _evaluate_rank_keys_batch(cards_batch)

    def evaluate_holdem_winners_ndarray(holes, board):  # type: ignore
        return _evaluate_holdem_winners_ndarray(holes, board)

except Exception:  # pragma: no cover - fallback to Python
    _evaluate_rank_key = _evaluate_rank_key_py  # type: ignore
    BestPokerHand = None  # type: ignore
    _evaluate_rank_keys_batch = None  # type: ignore

    def evaluate_rank_keys_batch(cards_batch: Sequence[Sequence[int | str]]):
        keys: List[Tuple[int, ...]] = []
        for seq in cards_batch:
            # normalize to ints (supports numpy integers via int(...))
            ints = [int(c) if not isinstance(c, str) else str_to_card(c) for c in seq]
            keys.append(_evaluate_rank_key(ints))
        return keys

    def evaluate_holdem_winners_ndarray(holes, board):
        # Fallback: accept array-like or list-like; convert to Python lists
        hb = []
        for h in holes:
            hb.append([int(c) if not isinstance(c, str) else str_to_card(c) for c in h])
        b = [int(c) if not isinstance(c, str) else str_to_card(c) for c in board]
        # Build combined and evaluate
        keys = []
        for h in hb:
            keys.append(_evaluate_rank_key([*h, *b]))
        best = max(keys)
        winners = [i for i, k in enumerate(keys) if k == best]
        return keys, winners
