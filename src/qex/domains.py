"""What an expression is about: stocks, a relation's sources, or its edges. Checked when it is parsed.

Every expression without a relation operator is about stocks, and is not checked here at all. With relations.py an
expression can also be about a relation's sources, per snapshot (SNAP) or per day (DAILY), or its edges (EDGE). A
domain is a pair: (STOCK, None), (SNAP, 'holds'), (DAILY, 'holds'), (EDGE, 'holds'); a constant fits any (ANY).

The rules:
    arithmetic, comparisons, logic, where, coalesce, math functions    their parts are about the same thing
    time-series operators        stocks, or a source's snapshots or days; not edges (an edge's past is prev())
    cross-sectional and group operators    stocks, or the sources of a day; not snapshots (the other sources'
                                 snapshots for a period are not all known on one day: write known(rel, x)), not edges
    every other operator         stocks only
    edge, dst, src, prev, over, known      as relations.py says

A violation is refused with a message that names the part and says what to write.
"""
from typing import Tuple

from .signal import Signal

STOCK, SNAP, DAILY, EDGE, ANY = "stock", "snapshot", "daily", "edge", "any"
_WORDS = {STOCK: "stocks", SNAP: "a source's snapshots", DAILY: "sources, day by day", EDGE: "edges"}


def _say(d) -> str:
    return _WORDS[d[0]] + (f" of {d[1]}" if d[1] else "")


def _label(s) -> str:
    from .missing import label
    try:
        return label(s)
    except Exception:
        return type(s).__name__


def uses_relations(signal: Signal) -> bool:
    from .missing import children
    from . import relations as R
    seen, stack = set(), [signal]
    while stack:
        s = stack.pop()
        if id(s) in seen:
            continue
        seen.add(id(s))
        if isinstance(s, (R.Edge, R.Dst, R.Src, R.Prev, R.Over, R.Known)):
            return True
        stack.extend(children(s))
    return False


def domain(signal: Signal) -> Tuple[str, object]:
    """What the expression is about: (STOCK, None), or (SNAP | DAILY | EDGE, the relation's name). Raises ValueError,
    naming the part, where the parts do not fit together."""
    if not uses_relations(signal):
        return (STOCK, None)
    return _check(signal, {})


def _check(s: Signal, seen: dict):
    if id(s) in seen:
        return seen[id(s)]
    from .missing import children
    from . import relations as R, operators as op, timeseries as ts, crosssection as xs, groups as gr, conditional as cond
    name = type(s).__name__

    def need(part, kinds, rel, what):
        d = _check(part, seen)
        if d[0] == ANY:
            return d
        if d[0] not in kinds or (d[1] is not None and rel is not None and d[1] != rel):
            raise ValueError(f"{_label(part)} is about {_say(d)}, and {what}")
        return d

    if isinstance(s, (op.Constant, op.NoneValue)):
        out = (ANY, None)
    elif isinstance(s, R.Edge):
        out = (EDGE, s.rel)
    elif isinstance(s, R.Dst):
        need(s.x, (STOCK,), None, f"dst('{s.rel}', x) carries a stock expression onto the edges")
        out = (EDGE, s.rel)
    elif isinstance(s, R.Src):
        need(s.m, (SNAP, DAILY), s.rel, f"src('{s.rel}', m) carries a value of {s.rel}'s sources onto their edges")
        out = (EDGE, s.rel)
    elif isinstance(s, R.Prev):
        need(s.e, (EDGE,), s.rel, f"prev('{s.rel}', e) takes a value of {s.rel}'s edges")
        out = (EDGE, s.rel)
    elif isinstance(s, R.Over):
        need(s.e, (EDGE,), s.rel, f"over('{s.rel}', e) adds up a value of {s.rel}'s edges")
        out = (SNAP, s.rel) if s.to == "source" else (STOCK, None)
    elif isinstance(s, R.Known):
        need(s.m, (SNAP,), s.rel, f"known('{s.rel}', m) takes a per-snapshot value of {s.rel}'s sources")
        out = (DAILY, s.rel)
    else:
        parts = [(c, _check(c, seen)) for c in children(s)]
        real = [(c, d) for c, d in parts if d[0] != ANY]
        if not real:                                              # a leaf (a field, a primitive) is about stocks;
            out = (ANY, None) if parts else (STOCK, None)         # arithmetic on constants (1 / 3) fits anything
        else:
            first = real[0][1]
            for c, d in real[1:]:
                if d != first:
                    raise ValueError(f"{_label(s)} combines {_label(real[0][0])}, about {_say(first)}, with {_label(c)}, "
                                     f"about {_say(d)}: carry one onto the other first (src, dst, over)")
            mod = type(s).__module__.rsplit(".", 1)[-1]
            elementwise = mod in ("operators", "conditional")
            series = mod == "timeseries"
            cross = mod in ("crosssection", "groups")
            if first[0] == STOCK or elementwise:
                out = first
            elif series and first[0] in (SNAP, DAILY):
                out = first
            elif series:
                raise ValueError(f"{_label(s)}: a time-series operator has no meaning on edges; an edge's value in its "
                                 f"source's previous snapshot is prev('{first[1]}', e)")
            elif cross and first[0] == DAILY:
                out = first
            elif cross and first[0] == SNAP:
                raise ValueError(f"{_label(s)} compares {first[1]}'s sources across one period's snapshots, which are "
                                 f"not all known on one day: write it on known('{first[1]}', ...), which compares the "
                                 f"sources current each day")
            elif cross:
                raise ValueError(f"{_label(s)}: a cross-sectional operator has no meaning on edges; add them up first "
                                 f"(over('{first[1]}', e, to='source') or to='stock')")
            else:
                raise ValueError(f"{_label(s)}: {name} works on stocks only, and its input is about {_say(first)}")
    seen[id(s)] = out
    return out
