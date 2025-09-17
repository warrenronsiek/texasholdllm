#!/usr/bin/env python3
"""
Benchmarks to show Cython/vectorized speedups vs toy imperative loops.

Usage:
  python scripts/benchmark.py

Notes:
  - If Cython extensions are compiled (cdeck, chand, cgame), batch/Cython paths
    will be used automatically.
  - Adjust N values to trade off precision vs speed.
"""

import time
import random
from typing import List
from pathlib import Path
import sys
import os

import numpy as np

# Ensure local src/ is importable when running from repo
try:
    from texasholdllm import (
        PokerDeck,
        BestDeck,
        BatchPokerDecks,
        BestBatchDeck,
        evaluate_rank_keys_batch,
        evaluate_holdem_winners_ndarray,
        batch_append_actions,
    )
except ModuleNotFoundError:
    sys.path.insert(0, os.path.abspath("src"))
    from texasholdllm import (
        PokerDeck,
        BestDeck,
        BatchPokerDecks,
        BestBatchDeck,
        evaluate_rank_keys_batch,
        evaluate_holdem_winners_ndarray,
        batch_append_actions,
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
    ms = best * 1000.0
    print(f"{label:<40} {ms:.2f} ms")
    return ms


def bench_eval_single(N=20000):
    random.seed(123)
    hands = [random.sample(range(52), 7) for _ in range(N)]

    def py_run():
        from texasholdllm.hand import _evaluate_rank_key_py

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

    # Toy imperative Python loop (pure)
    def py_loop():
        from texasholdllm.hand import _evaluate_rank_key_py

        out = []
        for i in range(arr.shape[0]):
            out.append(_evaluate_rank_key_py(arr[i].tolist()))
        return out

    # Cython single-call loop
    def cy_loop():
        out = []
        for i in range(arr.shape[0]):
            out.append(c_eval_key(arr[i].tolist()))
        return out

    # Vectorized/batch API (autoselects Cython if available)
    def batch_auto():
        return evaluate_rank_keys_batch(arr)

    t_py = bench(py_loop, label=f"Eval loop (Python)  N={N}")
    t_batch = bench(batch_auto, label=f"Eval batch (auto) N={N}")
    if CYTHON:
        t_cy = bench(cy_loop, label=f"Eval loop (Cython) N={N}")
        speedup_cy = t_py / t_cy if t_cy else float('inf')
        print(f"  speedup vs Python loop: {speedup_cy:.1f}x")
    speedup_batch = t_py / t_batch if t_batch else float('inf')
    print(f"  speedup of batch over Python loop: {speedup_batch:.1f}x")


def bench_decks_batch(n_decks=4096, k=5):
    bd_py = BatchPokerDecks(n_decks, seed=1)
    bd_best = BestBatchDeck(n_decks, seed=1)
    # Toy imperative: many independent decks drawn sequentially
    decks_list = [PokerDeck(seed=1 + i, shuffle=True) for i in range(n_decks)]

    def py_draw():
        _ = bd_py.draw_indices(k)

    def cy_draw():
        _ = bd_best.draw_indices(k)

    def toy_draw_loop():
        out = np.empty((n_decks, k), dtype=np.int64)
        for i, d in enumerate(decks_list):
            out[i, :] = d.draw_indices(k)
        return out

    t_toy = bench(toy_draw_loop, label=f"Draw loop (toys)  N={n_decks}, k={k}")
    t_py = bench(py_draw, label=f"Batch draw (Python) N={n_decks}, k={k}")
    t_best = bench(cy_draw, label=f"Batch draw (Best)   N={n_decks}, k={k}")
    print(f"  speedup Best vs toy loop: {t_toy/t_best:.1f}x | vs batch-py: {t_py/t_best:.1f}x")

    def py_deal():
        _ = bd_py.deal(2, 2)

    def cy_deal():
        _ = bd_best.deal(2, 2)

    def toy_deal_loop():
        out = np.empty((n_decks, 2, 2), dtype=np.int64)
        for i, d in enumerate(decks_list):
            out[i] = np.array(d.deal(2, 2), dtype=np.int64)
        return out

    t_toy_deal = bench(toy_deal_loop, label=f"Deal loop (toys)   N={n_decks}")
    t_py_deal = bench(py_deal, label=f"Batch deal (Python) N={n_decks}")
    t_best_deal = bench(cy_deal, label=f"Batch deal (Best)   N={n_decks}")
    print(
        f"  speedup Best vs toy loop: {t_toy_deal/t_best_deal:.1f}x | vs batch-py: {t_py_deal/t_best_deal:.1f}x"
    )


def bench_games_batch(n_games=5000, repeats=10):
    # Compare applying the same action across many games: toy loop vs cgame.batch
    from texasholdllm import Game

    games_toy = [Game(2, [20, 20], seed=i, shuffle=False) for i in range(n_games)]
    games_batch = [Game(2, [20, 20], seed=i, shuffle=False) for i in range(n_games)]

    def toy_apply_checks():
        for _ in range(repeats):
            for g in games_toy:
                g.append_action("CHECK")
            for g in games_toy:
                g.append_action("CHECK")

    def batch_apply_checks():
        for _ in range(repeats):
            batch_append_actions(games_batch, "CHECK")
            batch_append_actions(games_batch, "CHECK")

    t_toy = bench(toy_apply_checks, label=f"Games loop CHECK x2  N={n_games} R={repeats}")
    t_batch = bench(batch_apply_checks, label=f"Games batch CHECK x2 N={n_games} R={repeats}")
    print(f"  speedup batch vs toy loop: {t_toy/t_batch:.1f}x")


def bench_generation_compare(tmp_dir="bench_gen_out", total=1000, hands=30, workers=None):
    from texasholdllm.sim import run_generation, run_generation_parallel
    import shutil

    cfg_dir = Path(tmp_dir)
    cfg_dir.mkdir(parents=True, exist_ok=True)
    cfg_path = cfg_dir / "cfg.ini"
    out_dir_serial = cfg_dir / "serial"
    out_dir_parallel = cfg_dir / "parallel"

    # Write small config
    import configparser

    cfg = configparser.ConfigParser()
    cfg["game"] = {
        "total_games": str(total),
        "players_per_game": "3",
        "hands_per_game": str(hands),
        "small_blind": "1",
        "big_blind": "2",
        "starting_stack": "50",
        "auto_next_hand": "true",
        "out_dir": str(out_dir_serial),
        "seed": "42",
        "batch_size": "1024",
        "parallel_chunk": "256",
    }
    with open(cfg_path, "w", encoding="utf-8") as f:
        cfg.write(f)

    def serial_run():
        run_generation(str(cfg_path), verbose=False)

    def parallel_run():
        # Patch config to parallel out_dir for fair compare
        cfg.set("game", "out_dir", str(out_dir_parallel))
        with open(cfg_path, "w", encoding="utf-8") as f:
            cfg.write(f)
        run_generation_parallel(str(cfg_path), workers=workers, verbose=False)

    print("\n-- Generation (serial vs parallel) --")
    t_ser = bench(serial_run, label=f"Gen serial  total={total}, hands={hands}")
    try:
        t_par = bench(parallel_run, label=f"Gen parallel total={total}, hands={hands}")
        if t_par:
            print(f"  speedup parallel vs serial: {t_ser/t_par:.1f}x")
    except Exception as e:
        print(f"  parallel benchmark skipped ({e.__class__.__name__})")
    # Cleanup
    try:
        shutil.rmtree(cfg_dir)
    except Exception:
        pass


def main():
    print("Cython available:", CYTHON)
    bench_eval_single(N=10000)
    bench_eval_batch(N=20000)
    bench_decks_batch(n_decks=2048, k=7)
    bench_games_batch(n_games=10000)
    bench_generation_compare(total=500, hands=20)


if __name__ == "__main__":
    main()
