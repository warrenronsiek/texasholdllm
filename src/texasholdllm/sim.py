from __future__ import annotations

import configparser
import math
import os
from pathlib import Path
from typing import List, Sequence

import numpy as np

from . import Game, batch_append_actions
from concurrent.futures import ProcessPoolExecutor, as_completed


def run_generation(config_path: str | os.PathLike, verbose: bool = True) -> dict:
    cfg = configparser.ConfigParser()
    with open(config_path, "r", encoding="utf-8") as f:
        cfg.read_file(f)

    gsec = cfg["game"]
    total_games = gsec.getint("total_games", fallback=20000)
    players_per_game = gsec.getint("players_per_game", fallback=3)
    hands_per_game = gsec.getint("hands_per_game", fallback=1000)
    small_blind = gsec.getint("small_blind", fallback=1)
    big_blind = gsec.getint("big_blind", fallback=2)
    starting_stack = gsec.getint("starting_stack", fallback=100)
    auto_next_hand = gsec.getboolean("auto_next_hand", fallback=True)
    out_dir = Path(gsec.get("out_dir", fallback="game_outputs")).resolve()
    seed = gsec.getint("seed", fallback=12345)
    batch_size = gsec.getint("batch_size", fallback=2048)

    rng = np.random.default_rng(seed)
    out_dir.mkdir(parents=True, exist_ok=True)

    # Prepare all games in batches to bound memory
    def make_games(n: int, offset_seed: int) -> List[Game]:
        return [
            Game(
                players_per_game,
                [starting_stack] * players_per_game,
                seed=offset_seed + i,
                shuffle=False,
                small_blind=small_blind,
                big_blind=big_blind,
                post_blinds=True,
                auto_next_hand=auto_next_hand,
            )
            for i in range(n)
        ]

    # Action dictionary for random play; weighted toward CHECK/CALL
    action_vocab = np.array(["CHECK", "CALL", "BET 1", "RAISE 1", "FOLD"], dtype="<U7")
    action_probs = np.array([0.45, 0.35, 0.08, 0.07, 0.05], dtype=float)
    action_probs /= action_probs.sum()

    total_files = total_games
    written = 0
    made = 0
    seed_offset = 0

    while written < total_games:
        # Make a batch
        remaining = total_games - written
        n_batch = min(batch_size, remaining)
        games = make_games(n_batch, offset_seed=seed_offset)
        seed_offset += n_batch
        made += n_batch

        # Simulate games to hands_per_game hands using batch append for random actions
        # Each iteration applies one action per game; auto progression advances streets and hands
        target_hands = hands_per_game
        # Loop until all games reached target
        active_mask = np.ones(n_batch, dtype=bool)
        while active_mask.any():
            # Progress subset not yet done
            idx = np.nonzero(active_mask)[0]
            if idx.size == 0:
                break
            sub_games = [games[i] for i in idx]
            # Sample per-game actions
            acts = rng.choice(action_vocab, size=idx.size, p=action_probs)
            batch_append_actions(sub_games, acts)
            # Update mask: done when hand_no > target_hands
            for k, gi in zip(idx, sub_games):
                if gi.hand_no > target_hands:
                    active_mask[k] = False
            # Optional progress
            if verbose and rng.random() < 0.001:
                print(f"Progress: batch sim {np.mean([g.hand_no for g in games]):.1f}/{target_hands+1} hands")

        # Write outputs: one consolidated file per game with one long line per player
        for i, g in enumerate(games):
            gid = written + i
            final_path = out_dir / f"game_{gid:05d}.txt"
            with open(final_path, "w", encoding="utf-8") as out_f:
                for p in range(players_per_game):
                    content = g.serialize(pov=p).replace("\n", " ")
                    out_f.write(content)
                    if p != players_per_game - 1:
                        out_f.write("\n")
            if verbose and (gid + 1) % 1000 == 0:
                print(f"Wrote game {gid + 1}/{total_games}")
        written += n_batch

    return {
        "total_games": total_games,
        "players_per_game": players_per_game,
        "hands_per_game": hands_per_game,
        "out_dir": str(out_dir),
        "files": total_files,
    }


def _simulate_games_range(start_gid: int, count: int, hands_per_game: int, out_dir_str: str, seed: int) -> int:
    out_dir = Path(out_dir_str)
    rng = np.random.default_rng(seed)
    end_gid = start_gid + count
    # Build a batch of games with random players between 2 and 10
    n_list = rng.integers(2, 11, size=count, dtype=np.int64)
    games: list[Game] = []
    for i, n_players in enumerate(n_list.tolist()):
        g = Game(
            int(n_players),
            [100] * int(n_players),
            seed=int(seed + start_gid + i),
            shuffle=False,
            small_blind=1,
            big_blind=2,
            post_blinds=True,
            auto_next_hand=True,
        )
        games.append(g)

    # Random play until hand target reached for each game
    action_vocab = np.array(["CHECK", "CALL", "BET 1", "RAISE 1", "FOLD"], dtype="<U7")
    action_probs = np.array([0.5, 0.3, 0.08, 0.07, 0.05], dtype=float)
    action_probs /= action_probs.sum()
    done = np.zeros(count, dtype=bool)
    while not done.all():
        idx = np.nonzero(~done)[0]
        sub_games = [games[i] for i in idx]
        acts = rng.choice(action_vocab, size=idx.size, p=action_probs)
        batch_append_actions(sub_games, acts)
        # Update done
        for k, gi in zip(idx, sub_games):
            if gi.hand_no > hands_per_game:
                done[k] = True

    # Write outputs per game directly (one line per player)
    for offset, g in enumerate(games):
        gid = start_gid + offset
        final_path = out_dir / f"game_{gid:05d}.txt"
        with open(final_path, "w", encoding="utf-8") as out_f:
            for p in range(len(g.holes)):
                content = g.serialize(pov=p).replace("\n", " ")
                out_f.write(content)
                if p != len(g.holes) - 1:
                    out_f.write("\n")
    return count


def run_generation_parallel(config_path: str | os.PathLike, workers: int | None = None, verbose: bool = True) -> dict:
    cfg = configparser.ConfigParser()
    with open(config_path, "r", encoding="utf-8") as f:
        cfg.read_file(f)

    gsec = cfg["game"]
    total_games = gsec.getint("total_games", fallback=20000)
    hands_per_game = gsec.getint("hands_per_game", fallback=1000)
    out_dir = Path(gsec.get("out_dir", fallback="game_outputs")).resolve()
    seed = gsec.getint("seed", fallback=12345)
    chunk = gsec.getint("parallel_chunk", fallback=512)
    out_dir.mkdir(parents=True, exist_ok=True)

    if workers is None or workers <= 0:
        try:
            import os as _os

            workers = max(1, len(_os.sched_getaffinity(0)))  # type: ignore
        except Exception:
            workers = max(1, os.cpu_count() or 1)

    submitted = 0
    done = 0
    # Submit one large chunk per worker to reduce overhead
    try:
        import multiprocessing as mp

        ctx = mp.get_context("fork")  # prefer fork on POSIX
        ex = ProcessPoolExecutor(max_workers=workers, mp_context=ctx)
    except Exception:
        ex = ProcessPoolExecutor(max_workers=workers)
    with ex as pool:
        futures = []
        tasks = min(workers, total_games)
        base = total_games // tasks
        rem = total_games % tasks
        gid = 0
        for t in range(tasks):
            c = base + (1 if t < rem else 0)
            if c <= 0:
                continue
            fut = pool.submit(_simulate_games_range, gid, c, hands_per_game, str(out_dir), seed + gid)
            futures.append(fut)
            gid += c
        for fut in as_completed(futures):
            done += fut.result()
            if verbose:
                print(f"Completed {done}/{total_games} games")

    return {
        "total_games": total_games,
        "hands_per_game": hands_per_game,
        "out_dir": str(out_dir),
        "files": total_games,
        "workers": workers,
    }
