from .deck import (
    PokerDeck,
    BestDeck,
    BatchPokerDecks,
    BestBatchDeck,
    card_to_str,
    index_to_rank_suit,
)
from .hand import (
    PokerHand,
    evaluate_holdem,
    str_to_card,
    BestPokerHand,
    evaluate_rank_keys_batch,
    evaluate_holdem_winners_ndarray,
)
from .game import Game, GameAction, ActionType, Street
try:
    from .cgame import (
        batch_append_actions,
        batch_serialize,
        batch_next_street,
        batch_resolve_showdown,
        batch_next_hand,
    )  # type: ignore
except Exception:
    # Python fallbacks
    def batch_append_actions(games, actions, players=None):  # type: ignore
        # Broadcast scalar action/player if provided; validate lengths when arrays
        n = len(games)
        if isinstance(actions, str):
            acts_iter = [actions] * n
        else:
            # Accept numpy arrays or lists
            acts_iter = list(actions)
            if len(acts_iter) != n:
                raise ValueError("actions length must match games length")
        if players is None:
            for g, a in zip(games, acts_iter):
                g.append_action(a)
            return n
        if isinstance(players, (int,)):
            for g, a in zip(games, acts_iter):
                g.append_action(a, int(players))
            return n
        players_iter = list(players)
        if len(players_iter) != n:
            raise ValueError("players length must match games length")
        for g, a, p in zip(games, acts_iter, players_iter):
            g.append_action(a, int(p))
        return n

    def batch_serialize(games, povs):  # type: ignore
        if isinstance(povs, int):
            pv = povs
            return [g.serialize(pv) for g in games]
        return [g.serialize(p) for g, p in zip(games, povs)]

    def batch_next_street(games):  # type: ignore
        for g in games:
            g.next_street()
        return len(games)

    def batch_resolve_showdown(games):  # type: ignore
        winners = []
        stacks = []
        for g in games:
            w, s = g.resolve_showdown()
            winners.append(w)
            stacks.append(list(s))
        return winners, stacks

    def batch_next_hand(games):  # type: ignore
        for g in games:
            g.next_hand()
        return len(games)

__all__ = [
    "PokerDeck",
    "BestDeck",
    "BatchPokerDecks",
    "BestBatchDeck",
    "card_to_str",
    "index_to_rank_suit",
    "PokerHand",
    "BestPokerHand",
    "evaluate_holdem",
    "str_to_card",
    "evaluate_rank_keys_batch",
    "evaluate_holdem_winners_ndarray",
    "Game",
    "GameAction",
    "ActionType",
    "Street",
    "batch_append_actions",
    "batch_serialize",
    "batch_next_street",
    "batch_resolve_showdown",
    "batch_next_hand",
]
