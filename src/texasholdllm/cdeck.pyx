# cython: language_level=3
# cython: boundscheck=False, wraparound=False, cdivision=True, nonecheck=False

import numpy as np
cimport numpy as cnp

cdef inline unsigned int _xorshift32(unsigned int *state):
    cdef unsigned int x = state[0]
    if x == 0:
        x = 2463534242  # avoid zero state
    x ^= (x << 13)
    x ^= (x >> 17)
    x ^= (x << 5)
    state[0] = x
    return x

cdef inline int _rand_range(unsigned int *state, int n):
    """Return a random integer in [0, n). Simple modulus for small n."""
    return <int>(_xorshift32(state) % <unsigned int>n)

cdef inline char _rank_char(int rank_index):
    # 0..12 => '2','3','4','5','6','7','8','9','T','J','Q','K','A'
    cdef char ranks[13]
    ranks[0] = '2'; ranks[1] = '3'; ranks[2] = '4'; ranks[3] = '5'; ranks[4] = '6'
    ranks[5] = '7'; ranks[6] = '8'; ranks[7] = '9'; ranks[8] = 'T'; ranks[9] = 'J'
    ranks[10] = 'Q'; ranks[11] = 'K'; ranks[12] = 'A'
    return ranks[rank_index]

cdef inline char _suit_char(int suit_index):
    # 0..3 => 'C','D','H','S'
    cdef char suits[4]
    suits[0] = 'C'; suits[1] = 'D'; suits[2] = 'H'; suits[3] = 'S'
    return suits[suit_index]


cdef class CDeck:
    cdef unsigned char deck[52]
    cdef int pos
    cdef unsigned int state

    def __cinit__(self, seed: object = None, bint shuffle = True):
        cdef int i
        for i in range(52):
            self.deck[i] = <unsigned char>i
        self.pos = 0
        if seed is None:
            # Fallback seed using address/memory-based entropy
            self.state = <unsigned int>(<size_t>&self)
        else:
            self.state = <unsigned int>int(seed)
        if shuffle:
            self.shuffle()

    def shuffle(self, seed: object = None):
        cdef int i, j
        if seed is not None:
            self.state = <unsigned int>int(seed)
        # Fisher-Yates
        for i in range(51, 0, -1):
            j = _rand_range(&self.state, i + 1)
            self.deck[i], self.deck[j] = self.deck[j], self.deck[i]
        self.pos = 0

    def reset(self):
        cdef int i
        for i in range(52):
            self.deck[i] = <unsigned char>i
        self.pos = 0

    def remaining(self) -> int:
        return 52 - self.pos

    def __len__(self) -> int:
        return self.remaining()

    def draw_indices(self, int n):
        if n < 0:
            raise ValueError("n must be non-negative")
        if n > (52 - self.pos):
            raise ValueError("Cannot draw more cards than remain in deck")
        cdef int i
        cdef int start = self.pos
        cdef int end = start + n
        self.pos = end
        # Build Python list of ints
        out = [0] * n
        for i in range(n):
            out[i] = int(self.deck[start + i])
        return out

    def draw(self, int n = 1, bint as_str = False):
        cdef int i, idx, ri, si
        if n < 0:
            raise ValueError("n must be non-negative")
        if n > (52 - self.pos):
            raise ValueError("Cannot draw more cards than remain in deck")
        cdef int start = self.pos
        cdef int end = start + n
        self.pos = end
        if not as_str:
            out = [0] * n
            for i in range(n):
                out[i] = int(self.deck[start + i])
            return out
        else:
            # Return list of strings like 'AS'
            out = [None] * n
            cdef char r, s
            for i in range(n):
                idx = <int>self.deck[start + i]
                ri = idx % 13
                si = idx // 13
                r = _rank_char(ri)
                s = _suit_char(si)
                out[i] = chr(r) + chr(s)
            return out

    def deal(self, int num_players, int cards_each, bint as_str = False):
        if num_players <= 0 or cards_each <= 0:
            raise ValueError("num_players and cards_each must be positive")
        cdef int total = num_players * cards_each
        if total > (52 - self.pos):
            raise ValueError("Not enough cards to deal the requested hands")
        cdef int i, p, idx, ri, si
        cdef int start = self.pos
        cdef int cur = start
        self.pos = start + total
        if not as_str:
            out = [None] * num_players
            for p in range(num_players):
                out[p] = [0] * cards_each
            for i in range(cards_each):
                for p in range(num_players):
                    out[p][i] = int(self.deck[cur])
                    cur += 1
            return out


cdef class CBatchDeck:
    cdef cnp.uint8_t[:, :] deck
    cdef cnp.int32_t[:] pos
    cdef cnp.uint32_t[:] state
    cdef int n
    cdef object _deck_arr
    cdef object _pos_arr
    cdef object _state_arr

    def __cinit__(self, int n_decks, seed: object = None, bint shuffle = True):
        if n_decks <= 0:
            raise ValueError("n_decks must be positive")
        self.n = n_decks
        self._deck_arr = np.empty((n_decks, 52), dtype=np.uint8)
        self.deck = <cnp.uint8_t[:, :]> self._deck_arr
        self._pos_arr = np.zeros((n_decks,), dtype=np.int32)
        self.pos = <cnp.int32_t[:]> self._pos_arr
        self._state_arr = np.empty((n_decks,), dtype=np.uint32)
        self.state = <cnp.uint32_t[:]> self._state_arr
        cdef int i, j
        for i in range(n_decks):
            for j in range(52):
                self.deck[i, j] = <cnp.uint8_t>j
            if seed is None:
                self.state[i] = <unsigned int>(<size_t>&self) ^ (0x9E3779B9u * (i + 1))
            else:
                self.state[i] = <unsigned int>int(seed) ^ (0x9E3779B9u * (i + 1))
            self.pos[i] = 0
        if shuffle:
            self.shuffle()

    def shuffle(self, seed: object = None):
        cdef int i, j, k
        if seed is not None:
            for i in range(self.n):
                self.state[i] = <unsigned int>int(seed) ^ (0x9E3779B9u * (i + 1))
        for i in range(self.n):
            for j in range(51, 0, -1):
                k = _rand_range(&self.state[i], j + 1)
                self.deck[i, j], self.deck[i, k] = self.deck[i, k], self.deck[i, j]
            self.pos[i] = 0

    def reset(self):
        cdef int i, j
        for i in range(self.n):
            for j in range(52):
                self.deck[i, j] = <cnp.uint8_t>j
            self.pos[i] = 0

    def remaining(self):
        # Return numpy array of remaining per deck
        return 52 - np.asarray(self._pos_arr)

    def draw_indices(self, int k):
        if k < 0:
            raise ValueError("k must be non-negative")
        cdef int i, j, start
        for i in range(self.n):
            if self.pos[i] + k > 52:
                raise ValueError("Cannot draw more cards than remain in at least one deck")
        out = np.empty((self.n, k), dtype=np.int64)
        cdef cnp.int64_t[:, :] outmv = out
        for i in range(self.n):
            start = self.pos[i]
            for j in range(k):
                outmv[i, j] = <int>self.deck[i, start + j]
            self.pos[i] = start + k
        return out

    def draw(self, int k = 1, bint as_str = False):
        cdef int i, j, idx, ri, si
        if not as_str:
            return self.draw_indices(k)
        out = np.empty((self.n, k), dtype='<U2')
        for i in range(self.n):
            for j in range(k):
                idx = <int>self.deck[i, self.pos[i] + j]
                ri = idx % 13
                si = idx // 13
                out[i, j] = chr(_rank_char(ri)) + chr(_suit_char(si))
            self.pos[i] += k
        return out

    def deal(self, int num_players, int cards_each, bint as_str = False):
        if num_players <= 0 or cards_each <= 0:
            raise ValueError("num_players and cards_each must be positive")
        cdef int total = num_players * cards_each
        cdef int i, p, c, idx, ri, si
        for i in range(self.n):
            if self.pos[i] + total > 52:
                raise ValueError("Cannot draw more cards than remain in at least one deck")
        if not as_str:
            out = np.empty((self.n, num_players, cards_each), dtype=np.int64)
            cdef cnp.int64_t[:, :, :] mv = out
            for i in range(self.n):
                c = 0
                for c in range(cards_each):
                    for p in range(num_players):
                        mv[i, p, c] = <int>self.deck[i, self.pos[i]]
                        self.pos[i] += 1
            return out
        else:
            out = np.empty((self.n, num_players, cards_each), dtype='<U2')
            for i in range(self.n):
                for c in range(cards_each):
                    for p in range(num_players):
                        idx = <int>self.deck[i, self.pos[i]]
                        ri = idx % 13
                        si = idx // 13
                        out[i, p, c] = chr(_rank_char(ri)) + chr(_suit_char(si))
                        self.pos[i] += 1
            return out
        else:
            out = [None] * num_players
            cdef char r, s
            for p in range(num_players):
                out[p] = [None] * cards_each
            for i in range(cards_each):
                for p in range(num_players):
                    idx = <int>self.deck[cur]
                    ri = idx % 13
                    si = idx // 13
                    r = _rank_char(ri)
                    s = _suit_char(si)
                    out[p][i] = chr(r) + chr(s)
                    cur += 1
            return out
