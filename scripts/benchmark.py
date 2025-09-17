#!/usr/bin/env python3
"""
Lightweight benchmarks for deck operations and hand evaluation.

Usage:
  python scripts/benchmark.py

Notes:
  - If Cython extensions are compiled (cdeck, chand), Best* classes and
    C functions will be used; otherwise Python fallbacks run.
  - Adjust N values to trade off precision vs speed.
"""

import time
import random
from typing import List

import numpy as np

from src.texasholdllm import (
    PokerDeck,
    BestDeck,
    BatchPokerDecks,
    BestBatchDeck,
    evaluate_rank_keys_batch,
    evaluate_holdem_winners_ndarray,
)

try:
    from texasholdllm.chand import evaluate_rank_key as c_eval_key  # type: ignore
    CYTHON = True
except Exception:
    CYTHON = False


def bench(fn, *args, repeat=3, warmup=1, label="bench"):
    for _ in range(warmup):
        fn(*args)
    best = float("inf")
    for _ in range(repeat):
        t0 = time.perf_counter()
        fn(*args)
        best = min(best, time.perf_counter() - t0)
    print(f"{label:<40} {best*1000:.2f} ms")


def bench_eval_single(N=20000):
    random.seed(123)
    hands = [random.sample(range(52), 7) for _ in range(N)]

    def py_run():
        from src.texasholdllm.hand import _evaluate_rank_key_py

        for h in hands:
            _ = _evaluate_rank_key_py(h)

    def cy_run():
        for h in hands:
            _ = c_eval_key(h)

    bench(py_run, label=f"Eval single (Python) N={N}")
    if CYTHON:
        bench(cy_run, label=f"Eval single (Cython)  N={N}")


def bench_eval_batch(N=20000):
    random.seed(456)
    arr = np.array([random.sample(range(52), 7) for _ in range(N)], dtype=np.int64)

    def run():
        _ = evaluate_rank_keys_batch(arr)

    bench(run, label=f"Eval batch (auto)     N={N}")


def bench_decks_batch(n_decks=4096, k=5):
    bd_py = BatchPokerDecks(n_decks, seed=1)
    bd_best = BestBatchDeck(n_decks, seed=1)

    def py_draw():
        _ = bd_py.draw_indices(k)

    def cy_draw():
        _ = bd_best.draw_indices(k)

    bench(py_draw, label=f"Batch draw (Python)  N={n_decks}, k={k}")
    bench(cy_draw, label=f"Batch draw (Best)    N={n_decks}, k={k}")

    def py_deal():
        _ = bd_py.deal(2, 2)

    def cy_deal():
        _ = bd_best.deal(2, 2)

    bench(py_deal, label=f"Batch deal (Python)  N={n_decks}")
    bench(cy_deal, label=f"Batch deal (Best)    N={n_decks}")


def main():
    print("Cython available:", CYTHON)
    bench_eval_single(N=10000)
    bench_eval_batch(N=10000)
    bench_decks_batch(n_decks=2048, k=7)


if __name__ == "__main__":
    main()

