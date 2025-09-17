# cython: language_level=3
# cython: boundscheck=False, wraparound=False, cdivision=True, nonecheck=False, infer_types=True

import numpy as np
cimport numpy as cnp
from cpython.unicode cimport PyUnicode_AsUTF8AndSize
from cpython.long cimport PyLong_Check, PyLong_AsLong
from cpython.sequence cimport PySequence_Size

cdef inline int rank_from_index(int idx):
    # 0..12 => rank 2..14
    return (idx % 13) + 2

cdef inline int suit_from_index(int idx):
    # 0..51 => suit 0..3 (C,D,H,S)
    return idx // 13

cdef inline unsigned int bit_for_rank(int r):
    return <unsigned int>(1) << r

cdef inline int find_straight_high_from_mask(unsigned int mask):
    # Bits are set for ranks present at positions 2..14.
    # Also expect bit 1 set when Ace present for wheel check.
    cdef int high
    for high in range(14, 4, -1):
        if ((mask >> (high - 4)) & 0x1F) == 0x1F:
            return high
    return 0

cdef inline int rank_char_to_index(char rc):
    # '2'..'9','T','J','Q','K','A' -> 0..12
    if rc >= '2' and rc <= '9':
        return (rc - '2')
    elif rc == 'T':
        return 8
    elif rc == 'J':
        return 9
    elif rc == 'Q':
        return 10
    elif rc == 'K':
        return 11
    elif rc == 'A':
        return 12
    return -1

cdef inline int suit_char_to_index(char sc):
    # 'C','D','H','S' -> 0..3
    if sc == 'C':
        return 0
    elif sc == 'D':
        return 1
    elif sc == 'H':
        return 2
    elif sc == 'S':
        return 3
    return -1

cdef int str_to_card_c(object s) except *:
    cdef const char* cs
    cdef Py_ssize_t ln
    cs = PyUnicode_AsUTF8AndSize(s, &ln)
    if cs == NULL or ln != 2:
        raise ValueError("Invalid card code")
    cdef int r = rank_char_to_index(cs[0])
    cdef int su = suit_char_to_index(cs[1])
    if r < 0 or su < 0:
        raise ValueError("Invalid card code")
    return su * 13 + r


def evaluate_rank_key(cards):
    """Return rank key tuple for 5..7 cards (ints or 'AS')."""
    cdef int n
    cdef int i, idx, r, s
    cdef int counts[15]
    cdef int suits[4]
    cdef bint present[15]
    cdef unsigned int mask, fmask
    cdef bint fpres[15]
    cdef int flush_suit
    cdef int sf_high, st_high
    cdef int ranks_arr[7]
    cdef int suits_arr[7]
    cdef int q, t1, t2
    cdef int p, p1, p2
    cdef int k1, k2
    cdef int top[5]
    cdef int top5[5]
    cdef int tcnt
    cdef int c
    cdef int kc

    n = PySequence_Size(cards)
    if n < 5 or n > 7:
        raise ValueError("PokerHand requires 5 to 7 cards")

    for i in range(15):
        counts[i] = 0
        present[i] = 0
    for i in range(4):
        suits[i] = 0

    cdef object it = list(cards)
    for i in range(n):
        obj = it[i]
        if PyLong_Check(obj):
            idx = <int>PyLong_AsLong(obj)
        else:
            idx = str_to_card_c(obj)
        r = rank_from_index(idx)
        s = suit_from_index(idx)
        ranks_arr[i] = r
        suits_arr[i] = s
        counts[r] += 1
        suits[s] += 1
        present[r] = 1

    # Build overall rank mask; add wheel bit if Ace present
    mask = 0
    for r in range(2, 15):
        if present[r]:
            mask |= bit_for_rank(r)
    if present[14]:
        mask |= bit_for_rank(1)

    # Flush / Straight flush
    flush_suit = -1
    if suits[0] >= 5 or suits[1] >= 5 or suits[2] >= 5 or suits[3] >= 5:
        # choose suit with max count
        if suits[1] > suits[0]:
            flush_suit = 1
        else:
            flush_suit = 0
        if suits[2] > suits[flush_suit]:
            flush_suit = 2
        if suits[3] > suits[flush_suit]:
            flush_suit = 3

        # Build flush mask for straight-flush detection
        fmask = 0
        for r in range(15):
            fpres[r] = 0
        for i in range(n):
            if suits_arr[i] == flush_suit:
                fpres[ranks_arr[i]] = 1
        for r in range(2, 15):
            if fpres[r]:
                fmask |= bit_for_rank(r)
        if fpres[14]:
            fmask |= bit_for_rank(1)

        sf_high = find_straight_high_from_mask(fmask)
        if sf_high != 0:
            return (8, sf_high)

        # Flush tiebreaker: top 5 unique ranks in flush suit
        tcnt = 0
        for r in range(14, 1, -1):
            if fpres[r]:
                top[tcnt] = r
                tcnt += 1
                if tcnt == 5:
                    break
        while tcnt < 5:
            top[tcnt] = 0
            tcnt += 1
        return (5, top[0], top[1], top[2], top[3], top[4])

    # Four of a kind
    q = 0
    for r in range(14, 1, -1):
        if counts[r] == 4:
            q = r
            break
    if q != 0:
        for r in range(14, 1, -1):
            if r != q and present[r]:
                return (7, q, r)

    # Full house
    t1 = 0
    t2 = 0
    for r in range(14, 1, -1):
        if counts[r] >= 3:
            if t1 == 0:
                t1 = r
            elif t2 == 0:
                t2 = r
    if t1 != 0:
        p = 0
        for r in range(14, 1, -1):
            if r != t1 and counts[r] >= 2:
                p = r
                break
        if p == 0 and t2 != 0:
            p = t2
        if p != 0:
            return (6, t1, p)

    # Straight
    st_high = find_straight_high_from_mask(mask)
    if st_high != 0:
        return (4, st_high)

    # Three of a kind
    if t1 != 0:
        k1 = 0
        k2 = 0
        for r in range(14, 1, -1):
            if r != t1 and present[r]:
                if k1 == 0:
                    k1 = r
                elif k2 == 0:
                    k2 = r
                    break
        return (3, t1, k1, k2)

    # Two pair
    p1 = 0
    p2 = 0
    for r in range(14, 1, -1):
        if counts[r] >= 2:
            if p1 == 0:
                p1 = r
            elif p2 == 0:
                p2 = r
                break
    if p2 != 0:
        for r in range(14, 1, -1):
            if r != p1 and r != p2 and present[r]:
                return (2, p1, p2, r)
        return (2, p1, p2, 0)

    # One pair
    if p1 != 0:
        kc = 0
        for r in range(14, 1, -1):
            if r != p1 and present[r]:
                top[kc] = r
                kc += 1
                if kc == 3:
                    break
        while kc < 3:
            top[kc] = 0
            kc += 1
        return (1, p1, top[0], top[1], top[2])

    # High card
    c = 0
    for r in range(14, 1, -1):
        if present[r]:
            top5[c] = r
            c += 1
            if c == 5:
                break
    while c < 5:
        top5[c] = 0
        c += 1
    return (0, top5[0], top5[1], top5[2], top5[3], top5[4])


cdef class CPokerHand:
    cdef public tuple cards
    cdef public tuple rank_key

    def __cinit__(self, cards):
        self.cards = tuple(cards)
        self.rank_key = evaluate_rank_key(cards)

    @staticmethod
    def from_cards(cards):
        return CPokerHand(cards)

    def __richcmp__(self, other, int op):
        if not isinstance(other, CPokerHand):
            return NotImplemented
        if op == 0:  # <
            return self.rank_key < other.rank_key
        elif op == 1:  # <=
            return self.rank_key <= other.rank_key
        elif op == 2:  # ==
            return self.rank_key == other.rank_key
        elif op == 3:  # !=
            return self.rank_key != other.rank_key
        elif op == 4:  # >
            return self.rank_key > other.rank_key
        elif op == 5:  # >=
            return self.rank_key >= other.rank_key
        return NotImplemented

    def category_name(self):
        cdef int cat = <int>self.rank_key[0]
        if cat == 8:
            return "Straight Flush"
        elif cat == 7:
            return "Four of a Kind"
        elif cat == 6:
            return "Full House"
        elif cat == 5:
            return "Flush"
        elif cat == 4:
            return "Straight"
        elif cat == 3:
            return "Three of a Kind"
        elif cat == 2:
            return "Two Pair"
        elif cat == 1:
            return "One Pair"
        return "High Card"


def evaluate_holdem_fast(hole_cards, board):
    cdef list hands = []
    for hc in hole_cards:
        hands.append(CPokerHand([*hc, *board]))
    cdef CPokerHand best = hands[0]
    cdef Py_ssize_t i
    for i in range(1, len(hands)):
        if hands[i] > best:
            best = hands[i]
    winners = [i for i, h in enumerate(hands) if h == best]
    return hands, winners


def evaluate_rank_keys_batch(cards_batch):
    """Vectorized evaluator.

    Accepts either a 2D NumPy array of dtype int (shape NxK, K in [5,7]) or
    a list of sequences; returns a list of rank-key tuples.
    """
    cdef cnp.ndarray[cnp.int64_t, ndim=2] carr
    cdef int i, j, idx, r, s
    cdef int counts[15]
    cdef int suits[4]
    cdef bint present[15]
    cdef unsigned int mask, fmask
    cdef bint fpres[15]
    cdef int sf_high, st_high, flush_suit
    cdef int t1, t2, p1, p2, q
    cdef int top0, top1, top2, top3, top4
    cdef int N, K
    cdef int tcnt
    cdef int c

    try:
        arr = np.asarray(cards_batch, dtype=np.int64)
    except Exception:
        # Fall back to per-sequence evaluation (supports strings)
        return [evaluate_rank_key(seq) for seq in cards_batch]

    if arr.ndim != 2:
        raise ValueError("cards_batch must be a 2D array-like")
    N, K = arr.shape
    if K < 5 or K > 7:
        raise ValueError("Each hand must contain 5 to 7 cards")
    carr = arr

    results = []
    for i in range(N):
        # reset
        for j in range(15):
            counts[j] = 0
            present[j] = 0
        suits[0] = suits[1] = suits[2] = suits[3] = 0

        for j in range(K):
            idx = <int>carr[i, j]
            r = (idx % 13) + 2
            s = idx // 13
            counts[r] += 1
            suits[s] += 1
            present[r] = 1

        mask = 0
        for r in range(2, 15):
            if present[r]:
                mask |= (<unsigned int>1) << r
        if present[14]:
            mask |= (<unsigned int>1) << 1

        flush_suit = -1
        if suits[0] >= 5 or suits[1] >= 5 or suits[2] >= 5 or suits[3] >= 5:
            # argmax
            flush_suit = 0
            if suits[1] > suits[flush_suit]:
                flush_suit = 1
            if suits[2] > suits[flush_suit]:
                flush_suit = 2
            if suits[3] > suits[flush_suit]:
                flush_suit = 3

            # Straight flush check
            for r in range(15):
                fpres[r] = 0
            for j in range(K):
                if (carr[i, j] // 13) == flush_suit:
                    fpres[((<int>carr[i, j]) % 13) + 2] = 1
            fmask = 0
            for r in range(2, 15):
                if fpres[r]:
                    fmask |= (<unsigned int>1) << r
            if fpres[14]:
                fmask |= (<unsigned int>1) << 1
            sf_high = find_straight_high_from_mask(fmask)
            if sf_high != 0:
                results.append((8, sf_high))
                continue

            # Flush top five
            top0 = top1 = top2 = top3 = top4 = 0
            tcnt = 0
            for r in range(14, 1, -1):
                if fpres[r]:
                    if tcnt == 0:
                        top0 = r
                    elif tcnt == 1:
                        top1 = r
                    elif tcnt == 2:
                        top2 = r
                    elif tcnt == 3:
                        top3 = r
                    elif tcnt == 4:
                        top4 = r
                    tcnt += 1
                    if tcnt == 5:
                        break
            results.append((5, top0, top1, top2, top3, top4))
            continue

        # Quads
        q = 0
        for r in range(14, 1, -1):
            if counts[r] == 4:
                q = r
                break
        if q != 0:
            for r in range(14, 1, -1):
                if r != q and present[r]:
                    results.append((7, q, r))
                    break
            continue

        # Full house
        t1 = 0; t2 = 0
        for r in range(14, 1, -1):
            if counts[r] >= 3:
                if t1 == 0:
                    t1 = r
                elif t2 == 0:
                    t2 = r
        if t1 != 0:
            p1 = 0
            for r in range(14, 1, -1):
                if r != t1 and counts[r] >= 2:
                    p1 = r
                    break
            if p1 == 0 and t2 != 0:
                p1 = t2
            if p1 != 0:
                results.append((6, t1, p1))
                continue

        st_high = find_straight_high_from_mask(mask)
        if st_high != 0:
            results.append((4, st_high))
            continue

        if t1 != 0:
            # Trips
            top0 = top1 = 0
            for r in range(14, 1, -1):
                if r != t1 and present[r]:
                    if top0 == 0:
                        top0 = r
                    elif top1 == 0:
                        top1 = r
                        break
            results.append((3, t1, top0, top1))
            continue

        # Two pair
        p1 = p2 = 0
        for r in range(14, 1, -1):
            if counts[r] >= 2:
                if p1 == 0:
                    p1 = r
                elif p2 == 0:
                    p2 = r
                    break
        if p2 != 0:
            top0 = 0
            for r in range(14, 1, -1):
                if r != p1 and r != p2 and present[r]:
                    top0 = r
                    break
            results.append((2, p1, p2, top0))
            continue

        # One pair
        if p1 != 0:
            top0 = top1 = top2 = 0
            kc = 0
            for r in range(14, 1, -1):
                if r != p1 and present[r]:
                    if kc == 0:
                        top0 = r
                    elif kc == 1:
                        top1 = r
                    elif kc == 2:
                        top2 = r
                        break
                    kc += 1
            results.append((1, p1, top0, top1, top2))
            continue

        # High card
        top0 = top1 = top2 = top3 = top4 = 0
        c = 0
        for r in range(14, 1, -1):
            if present[r]:
                if c == 0:
                    top0 = r
                elif c == 1:
                    top1 = r
                elif c == 2:
                    top2 = r
                elif c == 3:
                    top3 = r
                elif c == 4:
                    top4 = r
                c += 1
                if c == 5:
                    break
        results.append((0, top0, top1, top2, top3, top4))

    return results


def evaluate_holdem_winners_ndarray(holes, board):
    """Winners for one Hold'em game with many players.

    holes: array-like (N,2) of int indices 0..51
    board: array-like (5,) of int indices 0..51
    Returns: (rank_keys, winners_idx)
    """
    holes_arr = np.asarray(holes, dtype=np.int64)
    board_arr = np.asarray(board, dtype=np.int64)
    if holes_arr.ndim != 2 or holes_arr.shape[1] != 2:
        raise ValueError("holes must be shape (N,2)")
    if board_arr.ndim != 1 or board_arr.shape[0] != 5:
        raise ValueError("board must be shape (5,)")

    N = holes_arr.shape[0]
    K = 7
    # Build (N,7) view without copying by iterating rows
    batch = np.empty((N, 7), dtype=np.int64)
    batch[:, 0:2] = holes_arr
    batch[:, 2:] = board_arr[None, :]
    keys = evaluate_rank_keys_batch(batch)
    best = max(keys)
    winners = [i for i, k in enumerate(keys) if k == best]
    return keys, winners
