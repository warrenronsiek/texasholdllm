# cython: language_level=3
# cython: boundscheck=False, wraparound=False, cdivision=True, nonecheck=False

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
