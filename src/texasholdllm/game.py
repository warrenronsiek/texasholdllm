from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import List, Optional, Sequence, Tuple

import numpy as np

from .deck import PokerDeck, BestDeck, card_to_str
from .hand import evaluate_holdem


class Street(int, Enum):
    PREFLOP = 0
    FLOP = 1
    TURN = 2
    RIVER = 3
    SHOWDOWN = 4


class ActionType(str, Enum):
    CHECK = "CHECK"
    BET = "BET"
    CALL = "CALL"
    RAISE = "RAISE"
    FOLD = "FOLD"
    BLIND = "BLIND"


@dataclass
class GameAction:
    street: Street
    player: int
    action: ActionType
    amount: int = 0  # chips moved from player into pot for this action
    meta: str = ""  # e.g., 'SB' or 'BB' for blinds


class Game:
    """
    Minimal Texas Hold'em game state with serialization from a player's POV.

    - Tracks N players, stacks, pot, hole cards, board, actions per street.
    - Does not enforce all betting rules; focuses on state tracking + serialization.
    - Use `next_street()` to deal FLOP/TURN/RIVER. Use `resolve_showdown()` to end.
    """

    def __init__(
        self,
        num_players: int,
        starting_stacks: Sequence[int],
        deck: Optional[PokerDeck] = None,
        seed: Optional[int] = None,
        shuffle: bool = True,
        dealer: int = 0,
        small_blind: int = 0,
        big_blind: int = 0,
        post_blinds: bool = True,
    ) -> None:
        if num_players <= 1:
            raise ValueError("num_players must be >= 2")
        if len(starting_stacks) != num_players:
            raise ValueError("starting_stacks length must equal num_players")
        self.n = int(num_players)
        self.stacks = [int(x) for x in starting_stacks]
        self.pot = 0
        self.deck = deck if deck is not None else BestDeck(seed=seed, shuffle=shuffle)
        # Deal hole cards
        self.holes: List[List[int]] = [self.deck.draw(2) for _ in range(self.n)]
        self.board: List[int] = []
        self.street: Street = Street.PREFLOP
        self.actions: List[GameAction] = []
        self.active: List[bool] = [True] * self.n
        # Dealer/blinds
        self.dealer = int(dealer) % self.n
        self.small_blind = int(small_blind)
        self.big_blind = int(big_blind)
        self.sb_idx = (self.dealer + 1) % self.n
        self.bb_idx = (self.dealer + 2) % self.n
        self.to_act: int = (self.dealer + 3) % self.n  # first to act preflop
        # Per-street contributions to handle CALL amounts in serialization
        self._street_contrib = [0] * self.n
        self._current_bet = 0
        # Result fields
        self.ended: bool = False
        self.winners: List[int] = []

        # Post blinds if configured
        if post_blinds and self.big_blind > 0:
            if self.small_blind > 0:
                moved = min(self.small_blind, self.stacks[self.sb_idx])
                self.stacks[self.sb_idx] -= moved
                self.pot += moved
                self._street_contrib[self.sb_idx] += moved
                self.actions.append(
                    GameAction(Street.PREFLOP, self.sb_idx, ActionType.BLIND, moved, meta="SB")
                )
            moved = min(self.big_blind, self.stacks[self.bb_idx])
            self.stacks[self.bb_idx] -= moved
            self.pot += moved
            self._street_contrib[self.bb_idx] += moved
            self._current_bet = max(self._current_bet, self._street_contrib[self.bb_idx])
            self.actions.append(
                GameAction(Street.PREFLOP, self.bb_idx, ActionType.BLIND, moved, meta="BB")
            )
            self.to_act = (self.bb_idx + 1) % self.n
        else:
            # No blinds configured: preserve legacy behavior (player 0 starts)
            self.to_act = 0

    # --- Turn order helpers ---
    def _next_active(self, idx: int) -> int:
        j = (idx + 1) % self.n
        for _ in range(self.n):
            if self.active[j]:
                return j
            j = (j + 1) % self.n
        return idx

    # --- Action application ---
    def act_check(self, player: int) -> None:
        self._assert_active_player(player)
        self.actions.append(GameAction(self.street, player, ActionType.CHECK, 0))
        self.to_act = self._next_active(player)

    def act_fold(self, player: int) -> None:
        self._assert_active_player(player)
        self.actions.append(GameAction(self.street, player, ActionType.FOLD, 0))
        self.active[player] = False
        self.to_act = self._next_active(player)
        # If only one remains, award pot immediately
        if sum(self.active) == 1:
            winner = self.active.index(True)
            self.stacks[winner] += self.pot
            self.pot = 0
            self.ended = True
            self.winners = [winner]
            self.street = Street.SHOWDOWN

    def act_bet(self, player: int, amount: int) -> None:
        self._assert_active_player(player)
        if amount <= 0:
            raise ValueError("bet amount must be positive")
        moved = min(amount, self.stacks[player])
        self.stacks[player] -= moved
        self.pot += moved
        self._street_contrib[player] += moved
        if self._street_contrib[player] > self._current_bet:
            self._current_bet = self._street_contrib[player]
        self.actions.append(GameAction(self.street, player, ActionType.BET, moved))
        self.to_act = self._next_active(player)

    def act_call(self, player: int) -> None:
        self._assert_active_player(player)
        needed = max(0, self._current_bet - self._street_contrib[player])
        moved = min(needed, self.stacks[player])
        self.stacks[player] -= moved
        self.pot += moved
        self._street_contrib[player] += moved
        self.actions.append(GameAction(self.street, player, ActionType.CALL, moved))
        self.to_act = self._next_active(player)

    def act_raise_to(self, player: int, total_this_street: int) -> None:
        self._assert_active_player(player)
        if total_this_street <= self._current_bet:
            raise ValueError("raise_to total must exceed current bet")
        needed = total_this_street - self._street_contrib[player]
        moved = min(needed, self.stacks[player])
        self.stacks[player] -= moved
        self.pot += moved
        self._street_contrib[player] += moved
        self._current_bet = self._street_contrib[player]
        self.actions.append(GameAction(self.street, player, ActionType.RAISE, moved))
        self.to_act = self._next_active(player)

    # --- Streets ---
    def next_street(self) -> None:
        if self.street == Street.PREFLOP:
            self.board.extend(self.deck.draw(3))
            self.street = Street.FLOP
        elif self.street == Street.FLOP:
            self.board.extend(self.deck.draw(1))
            self.street = Street.TURN
        elif self.street == Street.TURN:
            self.board.extend(self.deck.draw(1))
            self.street = Street.RIVER
        elif self.street == Street.RIVER:
            self.street = Street.SHOWDOWN
        else:
            return
        # Reset street bets
        self._street_contrib = [0 if self.active[i] else 0 for i in range(self.n)]
        self._current_bet = 0

    def resolve_showdown(self) -> Tuple[List[int], List[int]]:
        """Compute winners among active players, distribute pot equally.

        Returns (winners, stacks) for convenience.
        """
        if self.ended:
            return self.winners, self.stacks
        # Ensure we have 5 board cards if possible
        while len(self.board) < 5 and self.street != Street.SHOWDOWN:
            self.next_street()
        hole_cards = [self.holes[i] for i in range(self.n) if self.active[i]]
        active_idx = [i for i in range(self.n) if self.active[i]]
        if len(hole_cards) == 1:  # single winner remains
            w = active_idx[0]
            self.stacks[w] += self.pot
            self.pot = 0
            self.ended = True
            self.winners = [w]
            self.street = Street.SHOWDOWN
            return self.winners, self.stacks
        # Evaluate
        hands, winners_local = evaluate_holdem(hole_cards, self.board[:5])
        winners = [active_idx[i] for i in winners_local]
        split = self.pot // len(winners)
        for w in winners:
            self.stacks[w] += split
        self.pot -= split * len(winners)
        self.ended = True
        self.winners = winners
        self.street = Street.SHOWDOWN
        return winners, self.stacks

    # --- Serialization ---
    def serialize(self, pov: int) -> str:
        if not 0 <= pov < self.n:
            raise ValueError("pov out of range")
        parts: List[str] = []
        # POV hole cards
        pov_cards = " ".join(card_to_str(c) for c in self.holes[pov])
        parts.append(f"HOLE: {pov_cards}")
        # Button and blinds
        parts.append(f"BTN: P{self.dealer} | SB: P{self.sb_idx} | BB: P{self.bb_idx}")
        if self.small_blind or self.big_blind:
            parts.append(f"BLINDS: SB={self.small_blind} BB={self.big_blind}")

        # Board per street
        if self.board:
            if len(self.board) >= 3:
                parts.append(
                    "FLOP: " + " ".join(card_to_str(c) for c in self.board[:3])
                )
            if len(self.board) >= 4:
                parts.append("TURN: " + card_to_str(self.board[3]))
            if len(self.board) >= 5:
                parts.append("RIVER: " + card_to_str(self.board[4]))
        # Actions per street
        for st in (Street.PREFLOP, Street.FLOP, Street.TURN, Street.RIVER):
            st_actions = [a for a in self.actions if a.street == st]
            if not st_actions:
                continue
            label = {
                Street.PREFLOP: "PREFLOP",
                Street.FLOP: "FLOP-ACTIONS",
                Street.TURN: "TURN-ACTIONS",
                Street.RIVER: "RIVER-ACTIONS",
            }[st]
            tokens = []
            for a in st_actions:
                if a.action == ActionType.BLIND:
                    bt = a.meta if a.meta else "BLIND"
                    tokens.append(f"P{a.player}:{bt}{a.amount}")
                elif a.action in (ActionType.BET, ActionType.RAISE, ActionType.CALL):
                    tokens.append(f"P{a.player}:{a.action.value}{a.amount}")
                else:
                    tokens.append(f"P{a.player}:{a.action.value}")
            parts.append(f"{label}: {' '.join(tokens)}")
        # State markers
        parts.append(f"POT: {self.pot}")
        parts.append("STACKS: " + " ".join(str(s) for s in self.stacks))
        if self.ended:
            # Showdown: show active players' hole cards
            active_show = [i for i in range(self.n) if self.active[i]]
            if active_show:
                sd = []
                for i in active_show:
                    cards = " ".join(card_to_str(c) for c in self.holes[i])
                    sd.append(f"P{i}:{cards}")
                parts.append("SHOWDOWN: " + " ".join(sd))
            if pov in self.winners:
                parts.append("RESULT: WIN")
            elif not self.active[pov]:
                parts.append("RESULT: FOLD")
            else:
                parts.append("RESULT: LOSE")
        else:
            parts.append(f"TO_ACT: P{self.to_act}")
        return " | ".join(parts)

    # --- Utilities ---
    def _assert_active_player(self, player: int) -> None:
        if not (0 <= player < self.n) or not self.active[player]:
            raise ValueError("inactive or invalid player")

    # --- Action parsing/appending ---
    def append_action(self, action: str, player: Optional[int] = None) -> None:
        """Parse a simple action string and apply it for the given player.

        Accepted forms (case-insensitive):
        - "CHECK"
        - "FOLD"
        - "CALL"
        - "BET <amount>" (e.g., "BET 20")
        - "RAISE <amount>" (raise-by: increases current bet by <amount>)
        - "RAISE_TO <amount>" (raise-to total contribution this street)

        If `player` is None, uses `self.to_act` as the acting player.
        """
        if player is None:
            player = self.to_act
        self._assert_active_player(player)

        s = action.strip().upper()
        tokens = s.replace(":", " ").replace("=", " ").split()
        if not tokens:
            raise ValueError("empty action string")

        kind = tokens[0]
        amt: Optional[int] = None
        if len(tokens) >= 2 and tokens[1].isdigit():
            amt = int(tokens[1])

        if kind == "CHECK":
            self.act_check(player)
            return
        if kind == "FOLD":
            self.act_fold(player)
            return
        if kind == "CALL":
            self.act_call(player)
            return
        if kind == "BET":
            if amt is None:
                raise ValueError("BET requires an amount")
            self.act_bet(player, amt)
            return
        if kind == "RAISE_TO":
            if amt is None:
                raise ValueError("RAISE_TO requires an amount")
            self.act_raise_to(player, amt)
            return
        if kind == "RAISE":
            if amt is None:
                raise ValueError("RAISE requires an amount")
            target = max(self._current_bet, self._street_contrib[player]) + amt
            self.act_raise_to(player, target)
            return

        raise ValueError(f"Unrecognized action: {action!r}")
