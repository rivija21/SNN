"""
lfsr.py - bit-accurate 16-bit Galois LFSR used as the random source for
rate (Poisson-like) spike encoding.
"""

import numpy as np

TAPS = 0xB400
STEPS_PER_DRAW = 8
SEED = 0xACE1          # any non-zero value


def lfsr_step(state: int) -> int:
    """One Galois LFSR step. Pure integer function; mirrors one clock edge."""
    lsb = state & 1
    state >>= 1
    if lsb:
        state ^= TAPS
    return state


class LFSR16:
    """
    Stateful LFSR object, convenient for the structural (cycle-level) model.

    >>> g = LFSR16()
    >>> r = g.draw_byte()   # 8 steps, then return the low 8 bits
    """

    def __init__(self, seed: int = SEED):
        assert seed != 0, "LFSR seed must be non-zero (all-zero is a lock-up state)"
        self.state = seed

    def draw_byte(self) -> int:
        for _ in range(STEPS_PER_DRAW):
            self.state = lfsr_step(self.state)
        return self.state & 0xFF


def lfsr_byte_table(n_draws: int, seed: int = SEED) -> np.ndarray:
    """
    Precompute the first `n_draws` random bytes produced by LFSR16(seed).

    The vectorised golden model uses this table so that it does not have to
    run millions of Python-level LFSR steps. It is guaranteed to equal what
    LFSR16.draw_byte() returns, draw by draw (checked in self_test()).
    """
    out = np.empty(n_draws, dtype=np.uint8)
    g = LFSR16(seed)
    for i in range(n_draws):
        out[i] = g.draw_byte()
    return out


def self_test():
    # 1) Maximal length: the state must return to the seed after exactly 65535 steps.
    s, n = SEED, 0
    while True:
        s = lfsr_step(s)
        n += 1
        if s == SEED:
            break
    assert n == 65535, f"period {n}, expected 65535"
    # 2) Table and object agree.
    t = lfsr_byte_table(1000)
    g = LFSR16()
    assert all(t[i] == g.draw_byte() for i in range(1000))
    # 3) Roughly uniform bytes.
    t = lfsr_byte_table(65535)
    hist = np.bincount(t, minlength=256)
    assert hist.min() > 200 and hist.max() < 320
    print("lfsr self-test passed: period 65535, table == object, bytes ~uniform")


if __name__ == "__main__":
    self_test()
