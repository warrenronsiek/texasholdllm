from __future__ import annotations

import configparser
import math
import os
from pathlib import Path
from typing import List, Sequence

import numpy as np

from . import Game, batch_append_actions


def run_generation(config_path: str | os.PathLike, verbose: bool = True) -> dict:
    cfg = configparser.ConfigParser()
    with open(config_path, "r", encoding="utf-8") as f:
        cfg.read_file(f)

    gsec = cfg["game"]
    total_games = gsec.getint("total_games", fallback=40000)
    players_per_game = gsec.getint("players_per_game", fallback=3)
    hands_per_game = gsec.getint("hands_per_game", fallback=100)
    small_blind = gsec.getint("small_blind", fallback=1)
    big_blind = gsec.getint("big_blind", fallback=2)
    starting_stack = gsec.getint("starting_stack", fallback=100)
    auto_next_hand = gsec.getboolean("auto_next_hand", fallback=True)
    out_dir = Path(gsec.get("out_dir", fallback="game_outputs")).resolve()
    games_per_file = gsec.getint("games_per_file", fallback=1000)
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

    total_files = int(math.ceil(total_games / games_per_file))
    written = 0
    made = 0
    file_index = 0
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

        # Write outputs for this batch in files of up to games_per_file
        start = 0
        while start < n_batch:
            left_for_file = games_per_file - ((written) % games_per_file)
            chunk_n = min(left_for_file, n_batch - start)
            chunk = games[start : start + chunk_n]
            file_path = out_dir / f"games_{file_index:05d}.txt"
            with open(file_path, "a", encoding="utf-8") as f:
                for gi, g in enumerate(chunk):
                    f.write(f"GAME {written + gi}\n")
                    for p in range(players_per_game):
                        s = g.serialize(pov=p)
                        f.write(f"PLAYER {p}\n{s}\n\n")
            written += chunk_n
            start += chunk_n
            if written % games_per_file == 0:
                if verbose:
                    print(f"Wrote file {file_index} ({written}/{total_games} games)")
                file_index += 1

    return {
        "total_games": total_games,
        "players_per_game": players_per_game,
        "hands_per_game": hands_per_game,
        "out_dir": str(out_dir),
        "files": total_files,
    }

