# cython: language_level=3
# cython: boundscheck=False, wraparound=False, cdivision=True, nonecheck=False, infer_types=True

from cpython.unicode cimport PyUnicode_AsUTF8AndSize, PyUnicode_Check
from cpython.sequence cimport PySequence_Fast, PySequence_Fast_GET_ITEM
from cpython.sequence cimport PySequence_Size
from cpython.bool cimport PyBool_Check
from cpython.long cimport PyLong_Check, PyLong_AsLong


def batch_append_actions(games, actions, players=None):
    """Apply action strings to many Game objects efficiently.

    - games: iterable of Game-like objects exposing append_action(action, player)
    - actions: list[str] or a single str applied to all
    - players: None, list[int], or a single int. If None, uses each game's to_act.
    Returns the number of actions applied.
    """
    gseq = PySequence_Fast(games, "games must be a sequence")
    n = PySequence_Size(gseq)

    # Normalize actions to per-index
    if PyUnicode_Check(actions):
        acts = None
        scalar_action = actions
    else:
        acts = PySequence_Fast(actions, "actions must be a sequence or string")
        scalar_action = None
        # sanity: length must match n
        if PySequence_Size(acts) != n:
            raise ValueError("actions length must match games length")

    # Normalize players to per-index or scalar
    if players is None:
        pseq = None
        scalar_player = None
    else:
        if PyLong_Check(players):
            pseq = None
            scalar_player = <int>PyLong_AsLong(players)
        else:
            pseq = PySequence_Fast(players, "players must be a sequence or int")
            scalar_player = None
            if PySequence_Size(pseq) != n:
                raise ValueError("players length must match games length")

    cdef Py_ssize_t i
    cdef object g, a
    cdef int p
    cdef bint scalar_is_check = 0
    cdef bint scalar_is_call = 0
    cdef bint scalar_is_fold = 0
    cdef bint scalar_is_bet1 = 0
    cdef bint scalar_is_raise1 = 0
    cdef bint item_is_check
    cdef bint item_is_call
    cdef bint item_is_fold
    cdef bint item_is_bet1
    cdef bint item_is_raise1
    if scalar_action is not None:
        try:
            scalar_is_check = (<object>scalar_action) == "CHECK"
            scalar_is_call = (<object>scalar_action) == "CALL"
            scalar_is_fold = (<object>scalar_action) == "FOLD"
            scalar_is_bet1 = (<object>scalar_action) == "BET 1"
            scalar_is_raise1 = (<object>scalar_action) == "RAISE 1"
        except Exception:
            scalar_is_check = scalar_is_call = scalar_is_fold = scalar_is_bet1 = scalar_is_raise1 = 0

    for i in range(n):
        g = <object>PySequence_Fast_GET_ITEM(gseq, i)
        if acts is not None:
            a = <object>PySequence_Fast_GET_ITEM(acts, i)
            try:
                item_is_check = a == "CHECK"
                item_is_call = a == "CALL"
                item_is_fold = a == "FOLD"
                item_is_bet1 = a == "BET 1"
                item_is_raise1 = a == "RAISE 1"
            except Exception:
                item_is_check = item_is_call = item_is_fold = item_is_bet1 = item_is_raise1 = 0
        else:
            a = scalar_action
            item_is_check = scalar_is_check
            item_is_call = scalar_is_call
            item_is_fold = scalar_is_fold
            item_is_bet1 = scalar_is_bet1
            item_is_raise1 = scalar_is_raise1

        if pseq is not None:
            p = <int>PyLong_AsLong(<object>PySequence_Fast_GET_ITEM(pseq, i))
            if item_is_check:
                # call fast_check to avoid parsing overhead
                g.fast_check(p)
            elif item_is_call:
                g.fast_call(p)
            elif item_is_fold:
                g.fast_fold(p)
            elif item_is_bet1:
                g.fast_bet1(p)
            elif item_is_raise1:
                g.fast_raise1(p)
            else:
                g.append_action(a, p)
        else:
            if scalar_player is not None:
                if item_is_check:
                    g.fast_check(scalar_player)
                elif item_is_call:
                    g.fast_call(scalar_player)
                elif item_is_fold:
                    g.fast_fold(scalar_player)
                elif item_is_bet1:
                    g.fast_bet1(scalar_player)
                elif item_is_raise1:
                    g.fast_raise1(scalar_player)
                else:
                    g.append_action(a, scalar_player)
            else:
                if item_is_check:
                    g.fast_check()
                elif item_is_call:
                    g.fast_call()
                elif item_is_fold:
                    g.fast_fold()
                elif item_is_bet1:
                    g.fast_bet1()
                elif item_is_raise1:
                    g.fast_raise1()
                else:
                    g.append_action(a)
    return n


def batch_serialize(games, povs):
    """Serialize many games from player POVs.

    - games: iterable of Game-like objects exposing serialize(pov)
    - povs: list[int] or a single int applied to all
    Returns list[str].
    """
    gseq = PySequence_Fast(games, "games must be a sequence")
    n = PySequence_Size(gseq)

    if PyLong_Check(povs):
        pseq = None
        scalar_pov = <int>PyLong_AsLong(povs)
    else:
        pseq = PySequence_Fast(povs, "povs must be a sequence or int")
        scalar_pov = -1

    out = [None] * n
    cdef Py_ssize_t i
    cdef object g
    cdef int pov
    for i in range(n):
        g = <object>PySequence_Fast_GET_ITEM(gseq, i)
        if pseq is not None:
            pov = <int>PyLong_AsLong(<object>PySequence_Fast_GET_ITEM(pseq, i))
        else:
            pov = scalar_pov
        out[i] = g.serialize(pov)
    return out


def batch_next_street(games):
    gseq = PySequence_Fast(games, "games must be a sequence")
    n = PySequence_Size(gseq)
    cdef Py_ssize_t i
    cdef object g
    for i in range(n):
        g = <object>PySequence_Fast_GET_ITEM(gseq, i)
        g.next_street()
    return n


def batch_resolve_showdown(games):
    gseq = PySequence_Fast(games, "games must be a sequence")
    n = PySequence_Size(gseq)
    winners = [None] * n
    stacks = [None] * n
    cdef Py_ssize_t i
    cdef object g
    for i in range(n):
        g = <object>PySequence_Fast_GET_ITEM(gseq, i)
        w, s = g.resolve_showdown()
        winners[i] = w
        stacks[i] = list(s)
    return winners, stacks


def batch_next_hand(games):
    gseq = PySequence_Fast(games, "games must be a sequence")
    n = PySequence_Size(gseq)
    cdef Py_ssize_t i
    cdef object g
    for i in range(n):
        g = <object>PySequence_Fast_GET_ITEM(gseq, i)
        g.next_hand()
    return n
