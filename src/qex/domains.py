"""What an expression is about: nodes (stocks, or a relation's sources) or a relation's edges. Checked when it is parsed.

Every expression without a relation function is about stocks, and is not checked here at all. With relations.py there
are two kinds of value. A node value is a number per node per date, on a set of nodes: 'stock', or the set a
relation's sources belong to ('manager', 'insider'). An edge value is a number per edge of one relation. A kind is a
pair: (STOCK, None), (DAILY, 'manager'), (EDGE, 'holds'); a constant fits any (ANY).

The rules:
    arithmetic, comparisons, logic, where, coalesce, math functions    their parts are the same kind, on the same set
                                 or the same relation, or constants
    time-series operators        node values (along dates: a manager's number runs along sessions; to step by
                                 filings use prev); not edges (an edge's past is prev())
    cross-sectional operators    node values (across the nodes with a number that date); not edges
    every other operator         stocks only
    edge, dst, src, prev, over   as relations.py says

A violation is refused with a message that names the part and says what to write.
"""
from typing import Tuple

from .signal import Signal

STOCK, DAILY, EDGE, ANY = "stock", "daily", "edge", "any"


def _say(d) -> str:
    if d[0] == STOCK:
        return "stocks"
    if d[0] == EDGE:
        return f"edges of {d[1]}"
    return f"{d[1]}s, day by day"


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
        if isinstance(s, (R.Edge, R.Dst, R.Src, R.Prev, R.Over)):
            return True
        stack.extend(children(s))
    return False


def domain(signal: Signal) -> Tuple[str, object]:
    """What the expression is about: (STOCK, None), (DAILY, the set of sources) or (EDGE, the relation's name). Raises
    ValueError, naming the part, where the parts do not fit together."""
    if not uses_relations(signal):
        return (STOCK, None)
    return _check(signal, {})


def kind_of(signal: Signal) -> Tuple[str, object]:
    """The kind of a part of an expression that has already been checked (or STOCK, where it cannot be told)."""
    try:
        return _check(signal, {})
    except ValueError:
        return (STOCK, None)


def require_stock(signal: Signal, what: str = "an alpha") -> None:
    """Refuse an expression that is not about stocks: only a number per stock per date can be an alpha."""
    d = domain(signal)
    if d[0] not in (STOCK, ANY):
        raise ValueError(f"{what} is a value for each stock; this expression is about {_say(d)}: add it up into "
                         f"stocks with over(...)")


def _sources(rel) -> Tuple[str, object]:
    """The kind of a value about a relation's sources."""
    from .relations import meta
    m = meta(rel)
    return (STOCK, None) if m.source_set == "stock" else (DAILY, m.source_set)


def _check(s: Signal, seen: dict):
    if id(s) in seen:
        return seen[id(s)]
    from .missing import children
    from . import relations as R, operators as op
    name = type(s).__name__

    if isinstance(s, (op.Constant, op.NoneValue)):
        out = (ANY, None)
    elif isinstance(s, R.Edge):
        m = R.meta(s.rel)
        if m.attrs is not None and s.attr not in m.attrs:
            raise ValueError(f"the relation {s.rel} has no attribute {s.attr!r}: it has {', '.join(m.attrs)}")
        out = (EDGE, s.rel)
    elif isinstance(s, R.Dst):
        d = _check(s.x, seen)
        if d[0] not in (STOCK, ANY):
            raise ValueError(f"{_label(s.x)} is about {_say(d)}, and dst(x) carries a stock expression onto the edges")
        out = (EDGE, s.rel)
    elif isinstance(s, R.Src):
        d, want = _check(s.m, seen), _sources(s.rel)
        if d[0] != ANY and d != want:
            raise ValueError(f"src('{s.rel}', ...) takes a value about {s.rel}'s sources ({_say(want)}); "
                             f"{_label(s.m)} is about {_say(d)}")
        out = (EDGE, s.rel)
    elif isinstance(s, R.Prev):
        d, want = _check(s.v, seen), _sources(s.rel)
        if d[0] == ANY or d == (EDGE, s.rel):
            out = (EDGE, s.rel)
        elif d == want:
            out = d
        else:
            raise ValueError(f"prev('{s.rel}', {_label(s.v)}): prev takes a value of {s.rel}'s edges or a value about "
                             f"its sources ({_say(want)}); {_label(s.v)} is about {_say(d)}")
    elif isinstance(s, R.Over):
        d = _check(s.e, seen)
        if d[0] != ANY and d != (EDGE, s.rel):
            raise ValueError(f"{_label(s.e)} is about {_say(d)}, and over(e) adds up a value of {s.rel}'s edges")
        if s.where is not None:
            w = _check(s.where, seen)
            if w[0] != ANY and w != (EDGE, s.rel):
                raise ValueError(f"where={_label(s.where)}: where= takes a value of {s.rel}'s edges; {_label(s.where)} "
                                 f"is about {_say(w)}" + (": carry it onto the edges with dst" if w[0] == STOCK else ""))
        side = s.side()                                           # refuses a to= that is not one of the relation's words
        R._check_how(s.how, side, s.to)
        out = (STOCK, None) if side == "target" else _sources(s.rel)
    else:
        parts = [(c, _check(c, seen)) for c in children(s)]
        real = [(c, d) for c, d in parts if d[0] != ANY]
        if not real:                                              # a leaf (a field, a primitive) is about stocks;
            out = (ANY, None) if parts else (STOCK, None)         # arithmetic on constants (1 / 3) fits anything
        else:
            first = real[0][1]
            for c, d in real[1:]:
                if d != first:
                    if d[0] == EDGE and first[0] == EDGE:
                        raise ValueError(f"{_label(s)} combines edges of {first[1]} with edges of {d[1]}: add each "
                                         f"up first (over)")
                    if d[0] == DAILY and first[0] == DAILY:
                        raise ValueError(f"{_label(s)} combines a value about {first[1]}s with a value about {d[1]}s")
                    raise ValueError(f"{_label(s)} combines {_label(real[0][0])}, about {_say(first)}, with {_label(c)}, "
                                     f"about {_say(d)}: carry one onto the other first (src, dst, over)")
            mod = type(s).__module__.rsplit(".", 1)[-1]
            if first[0] == STOCK or mod in ("operators", "conditional"):
                out = first
            elif mod == "timeseries" and first[0] == DAILY:
                out = first
            elif mod == "timeseries":
                raise ValueError(f"{_label(s)}: a time-series operator has no meaning on edges; the same thing on the "
                                 f"edge this one replaced is prev(e)")
            elif mod == "crosssection" and first[0] == DAILY:
                out = first
            elif mod == "crosssection":
                raise ValueError(f"{_label(s)}: a cross-sectional operator has no meaning on edges; add them up first "
                                 f"(over(e, to='source') or over(e))")
            else:
                raise ValueError(f"{_label(s)}: {name} works on stocks only, and its input is about {_say(first)}")
    seen[id(s)] = out
    return out

