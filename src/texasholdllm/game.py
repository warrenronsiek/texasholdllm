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


@dataclass
class HandSnapshot:
    hand_no: int
    dealer: int
    sb_idx: int
    bb_idx: int
    small_blind: int
    big_blind: int
    stacks_start: List[int]
    stacks_end: List[int]
    holes: List[List[int]]
    board: List[int]
    street: Street
    actions: List[GameAction]
    pot: int
    ended: bool
    winners: List[int]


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
        auto_next_hand: bool = False,
    ) -> None:
        if num_players <= 1:
            raise ValueError("num_players must be >= 2")
        if len(starting_stacks) != num_players:
            raise ValueError("starting_stacks length must equal num_players")
        self.n = int(num_players)
        self.stacks = [int(x) for x in starting_stacks]
        self.pot = 0
        self.deck = deck if deck is not None else BestDeck(seed=seed, shuffle=shuffle)
        # Session fields and blinds config
        self.dealer = int(dealer) % self.n
        self.small_blind = int(small_blind)
        self.big_blind = int(big_blind)
        self.hand_no = 0
        self.hand_history: List[HandSnapshot] = []
        # Auto progression settings
        self.auto_next_hand = bool(auto_next_hand)
        # Start first hand
        self._start_hand(post_blinds=post_blinds)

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
        # Mark as acted for this street
        if hasattr(self, "_actors_needed"):
            try:
                self._actors_needed.discard(player)
            except Exception:
                pass
        self.to_act = self._next_active(player)

    def act_fold(self, player: int) -> None:
        self._assert_active_player(player)
        self.actions.append(GameAction(self.street, player, ActionType.FOLD, 0))
        self.active[player] = False
        if hasattr(self, "_actors_needed"):
            try:
                self._actors_needed.discard(player)
            except Exception:
                pass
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
        # New aggression: everyone else must act
        if hasattr(self, "_actors_needed"):
            self._actors_needed = {i for i in range(self.n) if self.active[i] and i != player}
        self.to_act = self._next_active(player)

    def act_call(self, player: int) -> None:
        self._assert_active_player(player)
        needed = max(0, self._current_bet - self._street_contrib[player])
        moved = min(needed, self.stacks[player])
        self.stacks[player] -= moved
        self.pot += moved
        self._street_contrib[player] += moved
        self.actions.append(GameAction(self.street, player, ActionType.CALL, moved))
        if hasattr(self, "_actors_needed"):
            try:
                self._actors_needed.discard(player)
            except Exception:
                pass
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
        if hasattr(self, "_actors_needed"):
            self._actors_needed = {i for i in range(self.n) if self.active[i] and i != player}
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
        # Reset actors-needed for the new street
        self._actors_needed = {i for i in range(self.n) if self.active[i]}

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

    def next_hand(self, post_blinds: bool = True) -> None:
        """Finish current hand into history (snapshot), rotate dealer, and start a new hand."""
        if self.hand_no >= 1:
            self._save_current_hand_snapshot()
        self.dealer = (self.dealer + 1) % self.n
        self._start_hand(post_blinds=post_blinds)

    # --- Internal helpers for multi-hand ---
    def _start_hand(self, post_blinds: bool) -> None:
        # Reset per-hand state
        self.hand_no += 1
        self.pot = 0
        self.board = []
        self.street = Street.PREFLOP
        self.actions = []
        self.active = [True] * self.n
        self.sb_idx = (self.dealer + 1) % self.n
        self.bb_idx = (self.dealer + 2) % self.n
        self._street_contrib = [0] * self.n
        self._current_bet = 0
        self.ended = False
        self.winners = []
        self._actors_needed = {i for i in range(self.n) if True}
        # Snapshot stacks at start of hand
        self._hand_start_stacks = list(self.stacks)
        # Shuffle and deal
        self.deck.shuffle()
        self.holes = [self.deck.draw(2) for _ in range(self.n)]
        # Post blinds and set first to act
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
            self.to_act = 0

    def _save_current_hand_snapshot(self) -> None:
        snap = HandSnapshot(
            hand_no=self.hand_no,
            dealer=self.dealer,
            sb_idx=self.sb_idx,
            bb_idx=self.bb_idx,
            small_blind=self.small_blind,
            big_blind=self.big_blind,
            stacks_start=list(self._hand_start_stacks),
            stacks_end=list(self.stacks),
            holes=[list(h) for h in self.holes],
            board=list(self.board),
            street=self.street,
            actions=list(self.actions),
            pot=self.pot,
            ended=self.ended,
            winners=list(self.winners),
        )
        self.hand_history.append(snap)

    # --- Serialization ---
    def serialize(self, pov: int) -> str:
        if not 0 <= pov < self.n:
            raise ValueError("pov out of range")
        parts: List[str] = []

        def render_section(
            hand_no: int,
            dealer: int,
            sb_idx: int,
            bb_idx: int,
            small_blind: int,
            big_blind: int,
            stacks_start: Sequence[int],
            holes: Sequence[Sequence[int]],
            board: Sequence[int],
            actions: Sequence[GameAction],
            ended: bool,
            winners: Sequence[int],
            is_current: bool,
        ) -> List[str]:
            pp: List[str] = []
            pp.append(f"HAND {hand_no}")
            pp.append(f"BTN: P{dealer} | SB: P{sb_idx} | BB: P{bb_idx}")
            if small_blind or big_blind:
                pp.append(f"BLINDS: SB={small_blind} BB={big_blind}")
            # Chips at hand start and POV hole cards
            chips_start = stacks_start[pov]
            pov_cards = " ".join(card_to_str(c) for c in holes[pov])
            pp.append(f"CHIPS_START: {chips_start} | HOLE: {pov_cards}")
            # Board
            if board:
                if len(board) >= 3:
                    pp.append("FLOP: " + " ".join(card_to_str(c) for c in board[:3]))
                if len(board) >= 4:
                    pp.append("TURN: " + card_to_str(board[3]))
                if len(board) >= 5:
                    pp.append("RIVER: " + card_to_str(board[4]))
            # Actions
            for st in (Street.PREFLOP, Street.FLOP, Street.TURN, Street.RIVER):
                st_actions = [a for a in actions if a.street == st]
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
                pp.append(f"{label}: {' '.join(tokens)}")
            # Markers
            if is_current:
                pp.append(f"POT: {self.pot}")
                pp.append("STACKS: " + " ".join(str(s) for s in self.stacks))
            if ended:
                sd = []
                for i in range(self.n):
                    cards = " ".join(card_to_str(c) for c in holes[i])
                    sd.append(f"P{i}:{cards}")
                if sd:
                    pp.append("SHOWDOWN: " + " ".join(sd))
                if pov in winners:
                    pp.append("RESULT: WIN")
                else:
                    pp.append("RESULT: LOSE")
            else:
                if is_current:
                    pp.append(f"TO_ACT: P{self.to_act}")
            return pp

        # Render previous hands
        for snap in self.hand_history:
            parts.extend(
                render_section(
                    snap.hand_no,
                    snap.dealer,
                    snap.sb_idx,
                    snap.bb_idx,
                    snap.small_blind,
                    snap.big_blind,
                    snap.stacks_start,
                    snap.holes,
                    snap.board,
                    snap.actions,
                    snap.ended,
                    snap.winners,
                    False,
                )
            )

        # Render current hand
        parts.extend(
            render_section(
                self.hand_no,
                self.dealer,
                self.sb_idx,
                self.bb_idx,
                self.small_blind,
                self.big_blind,
                self._hand_start_stacks,
                self.holes,
                self.board,
                self.actions,
                self.ended,
                self.winners,
                True,
            )
        )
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

        progressed = False
        if kind == "CHECK":
            self.act_check(player)
            progressed = True
        elif kind == "FOLD":
            self.act_fold(player)
            progressed = True
        elif kind == "CALL":
            self.act_call(player)
            progressed = True
        elif kind == "BET":
            if amt is None:
                raise ValueError("BET requires an amount")
            self.act_bet(player, amt)
            progressed = True
        elif kind == "RAISE_TO":
            if amt is None:
                raise ValueError("RAISE_TO requires an amount")
            self.act_raise_to(player, amt)
            progressed = True
        elif kind == "RAISE":
            if amt is None:
                raise ValueError("RAISE requires an amount")
            target = max(self._current_bet, self._street_contrib[player]) + amt
            self.act_raise_to(player, target)
            progressed = True
        else:
            raise ValueError(f"Unrecognized action: {action!r}")

        # Auto progress round-end and showdown
        if progressed:
            self._post_action_progress(player)
        return

    # Fast-path helpers for batch operations
    def fast_check(self, player: Optional[int] = None) -> None:
        if player is None:
            player = self.to_act
        self.act_check(player)
        self._post_action_progress(player)

    def fast_call(self, player: Optional[int] = None) -> None:
        if player is None:
            player = self.to_act
        self.act_call(player)
        self._post_action_progress(player)

    def fast_fold(self, player: Optional[int] = None) -> None:
        if player is None:
            player = self.to_act
        self.act_fold(player)
        self._post_action_progress(player)

    def fast_bet1(self, player: Optional[int] = None) -> None:
        if player is None:
            player = self.to_act
        self.act_bet(player, 1)
        self._post_action_progress(player)

    def fast_raise1(self, player: Optional[int] = None) -> None:
        if player is None:
            player = self.to_act
        target = max(self._current_bet, self._street_contrib[player]) + 1
        self.act_raise_to(player, target)
        self._post_action_progress(player)

    def _post_action_progress(self, last_actor: int) -> None:
        # If the hand already ended due to a fold-all-but-one
        if self.ended:
            if self.auto_next_hand:
                self.next_hand()
            return
        need = getattr(self, "_actors_needed", None)
        if isinstance(need, set) and len(need) == 0:
            if self.street == Street.RIVER:
                self.next_street()
                self.resolve_showdown()
                if self.auto_next_hand:
                    self.next_hand()
            else:
                self.next_street()
                self.to_act = self._next_active(last_actor)
