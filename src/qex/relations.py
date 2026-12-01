"""Relations: expressions over the edges between entities (a prototype).

Every other qex expression gives a value per date and stock. A relation is a set of dated edges from a source entity
to a stock: a manager HOLDS a stock (13F), an insider TRADES one. With it, an expression can be about three things:

    a stock      date x stock            every expression until now
    a source     one value per source snapshot (a manager's 13F for a quarter), or per date and source
    an edge      one value per edge of a snapshot (one holding in one 13F)

and five operators move between them. With `holds` the relation's name in the data (data['relations']['holds']):

    edge('holds', 'shares')        an attribute of each edge                                             -> edge
    dst('holds', x)                a stock expression carried onto the edges: its value at the end of
                                   each snapshot's period (shares outstanding at the quarter's end)       -> edge
    src('holds', m)                a source expression carried onto its edges                             -> edge
    prev('holds', e)               the same edge in the source's previous snapshot: 0 if the source had
                                   one and the edge was not in it, missing if it had none                 -> edge
    over('holds', e, to='source')  the edges of each snapshot added up: one value per snapshot           -> source
    over('holds', e, to='stock')   the edges into each stock added up, day by day, over each source's
                                   current snapshot                                                      -> stock
    known('holds', m)              a per-snapshot source value day by day: each source's current
                                   snapshot's value                                                      -> source, daily

how='sum' (the default), 'count' (edges with a value that is not 0 or missing) or 'mean'.

Point in time. A snapshot is CURRENT from the session it is known (the relation's `known`, set by the data: for a 13F
the session after it was filed) while it is the source's latest period known and its period ended at most the
relation's stale_days before. over(..., to='stock') and known() use only current snapshots, so a day's value uses
nothing filed after it. A snapshot's own values (its edges, its totals, its change from the source's previous
snapshot) are known when it is. A comparison ACROSS sources is not: on the day one 13F is filed, the other filers'
are mostly not in. So cross-sectional operators (rank, zscore, ...) are refused on per-snapshot source values and
allowed on known(...) of them, where rank() ranks among the sources current that day; src() of a daily source value
takes it on the day the snapshot became known and holds it for the snapshot's life.

Existing operators are unchanged and work in any of these: arithmetic, comparisons, where and the math functions
edge by edge or snapshot by snapshot; time-series operators along a source's snapshots (ts_mean(x, 4): its last 4
quarters) or along days; cross-sectional operators across the sources of a day. domains.py checks an expression's
parts fit together when it is parsed. The cross-sectional universe is the stocks': every part of an expression inside
a relation operator is computed with no universe.

A snapshot's edges include the ones that ended: a stock in the source's previous snapshot and not in this one is an
edge here with its attributes 0, so a change (edge less prev) sees an exit. Count holdings with a condition
(over('holds', edge('holds', 'shares') > 0, to='stock', how='count')), not with a bare 1.
"""
from contextlib import contextmanager
from typing import Dict, Optional

import numpy as np
import pandas as pd

from .signal import Signal
from . import universe as _uni

COL = "e"                                   # an edge value's one column
HOWS = ("sum", "count", "mean")


class Relation:
    """Dated edges from sources to stocks, in snapshots (a source's whole set of edges for a period).

    sources, targets: the source ids and the stocks (pd.Index); periods: the snapshots' period ends, ascending
    (pd.DatetimeIndex). Per edge: period, source, target (integer codes into those) and attrs {name: values}. known:
    periods x sources, the session from which each snapshot counts (NaT: the source has none for the period).
    stale_days: a snapshot counts while its period ended at most this many days before."""

    def __init__(self, name, sources, targets, periods, period, source, target, attrs, known, stale_days=200):
        self.name = name
        self.sources, self.targets, self.periods = pd.Index(sources), pd.Index(targets), pd.DatetimeIndex(periods)
        order = np.lexsort((period, target, source))               # by source, stock, period: an edge's past is the row before
        self.period = np.asarray(period)[order].astype(np.int32)
        self.source = np.asarray(source)[order].astype(np.int32)
        self.target = np.asarray(target)[order].astype(np.int32)
        self.attrs = {k: np.asarray(v, dtype=np.float32)[order] for k, v in attrs.items()}
        self.known = np.asarray(known, dtype="datetime64[D]")
        self.stale_days = stale_days
        n = len(self.period)
        has = ~np.isnat(self.known)
        prev_ok = np.zeros_like(has)                                 # the period before filed, and known no later
        prev_ok[1:] = has[1:] & has[:-1] & (self.known[:-1] <= self.known[1:])
        same = np.zeros(n, bool)
        same[1:] = ((self.source[1:] == self.source[:-1]) & (self.target[1:] == self.target[:-1])
                    & (self.period[1:] == self.period[:-1] + 1))
        self.prev_row = np.where(same, np.arange(n) - 1, -1)
        self.prev_ok = prev_ok[self.period, self.source]
        self._spans = {}

    def __len__(self):
        return len(self.period)

    def spans(self, dates: pd.DatetimeIndex):
        """Per snapshot (periods x sources): the first row of dates it is current on and the row after the last
        (start >= end: never current)."""
        key = (len(dates), dates[0], dates[-1])
        if key not in self._spans:
            d = dates.to_numpy().astype("datetime64[D]")
            far = np.datetime64("2262-01-01")
            k = np.where(np.isnat(self.known), far, self.known)
            later = np.full_like(k, far)                             # the earliest a later period becomes known
            later[:-1] = np.minimum.accumulate(k[::-1], axis=0)[::-1][1:]
            stale = (self.periods.to_numpy().astype("datetime64[D]") + np.timedelta64(self.stale_days, "D"))[:, None]
            start = np.searchsorted(d, k, side="left")
            end = np.minimum(np.searchsorted(d, later, side="left"), np.searchsorted(d, stale, side="right"))
            end = np.where(np.isnat(self.known), start, np.maximum(end, start))
            self._spans = {key: (start, end)}
        return self._spans[key]

    def period_rows(self, dates: pd.DatetimeIndex) -> np.ndarray:
        """Per period: the last row of dates on or before its end (-1: none)."""
        return np.searchsorted(dates.to_numpy(), self.periods.to_numpy(), side="right") - 1


def relation(data, name) -> Relation:
    try:
        rels = data["relations"]
    except Exception:
        rels = None
    if not rels or name not in rels:
        raise ValueError(f"no relation named {name!r} in the data: data['relations'] has "
                         f"{', '.join(sorted(rels)) if rels else 'none'}")
    return rels[name]


@contextmanager
def _no_universe():
    """Compute with no cross-sectional universe: the universe is the stocks', and sources and edges are not stocks."""
    old = _uni._mask, _uni._token
    _uni._mask, _uni._token = None, None
    try:
        yield
    finally:
        _uni._mask, _uni._token = old


def _inner(signal: Signal, data):
    with _no_universe():
        return signal.evaluate(data)


def _dates(data) -> pd.DatetimeIndex:
    from .data import panel
    return pd.DatetimeIndex(panel(data, "close").index)


def _edge_frame(values) -> pd.DataFrame:
    return pd.DataFrame({COL: np.asarray(values, dtype=np.float32)})


def _edge_values(frame, rel) -> np.ndarray:
    """An edge expression's values, one per edge (a constant is the same on every edge)."""
    if isinstance(frame, pd.DataFrame):
        v = frame[COL].to_numpy() if COL in frame else frame.iloc[:, 0].to_numpy()
        if len(v) != len(rel):
            raise ValueError(f"an edge value of {rel.name} has {len(rel):,} rows, not {len(v):,}: it is not about its edges")
        return v
    return np.full(len(rel), float(frame), dtype=np.float32)


def _running(add: np.ndarray, rem: np.ndarray) -> np.ndarray:
    """The running sum down the rows of add - rem, compensated (Neumaier): a value that stays after a far larger one
    has come and gone is kept, where a plain cumulative sum leaves the large one's rounding in its place."""
    s = np.zeros(add.shape[1]); c = np.zeros(add.shape[1]); out = np.empty_like(add)
    for t in range(add.shape[0]):
        for x in (add[t], -rem[t]):
            tmp = s + x
            c += np.where(np.abs(s) >= np.abs(x), (s - tmp) + x, (x - tmp) + s)
            s = tmp
        out[t] = s + c
    return out


class Edge(Signal):
    """edge(rel, attr): an attribute of each edge."""

    def __init__(self, rel: str, attr: str):
        self.rel, self.attr = rel, attr

    def _compute(self, data):
        r = relation(data, self.rel)
        if self.attr not in r.attrs:
            raise ValueError(f"the relation {self.rel} has no attribute {self.attr!r}: it has {', '.join(sorted(r.attrs))}")
        return _edge_frame(r.attrs[self.attr])

    def _cache_key(self):
        return ("Edge", self.rel, self.attr)


class Dst(Signal):
    """dst(rel, x): a stock expression on the edges, its value at the end of each snapshot's period."""

    def __init__(self, rel: str, x: Signal):
        self.rel, self.x = rel, x

    def _compute(self, data):
        r = relation(data, self.rel)
        X = _inner(self.x, data)
        rows = r.period_rows(pd.DatetimeIndex(X.index))
        cols = X.columns.get_indexer(r.targets)
        v = X.to_numpy(dtype=float)
        v = np.where((rows >= 0)[:, None] & (cols >= 0)[None, :], v[np.maximum(rows, 0)][:, np.maximum(cols, 0)], np.nan)
        return _edge_frame(v[r.period, r.target])

    def _cache_key(self):
        return ("Dst", self.rel, self.x._cache_key())


class Src(Signal):
    """src(rel, m): a source expression on its edges. A per-snapshot value is its snapshot's; a daily one is taken on
    the day the snapshot became known."""

    def __init__(self, rel: str, m: Signal):
        self.rel, self.m = rel, m

    def _compute(self, data):
        from .domains import domain, DAILY
        r = relation(data, self.rel)
        M = _inner(self.m, data)
        if not isinstance(M, pd.DataFrame):
            return _edge_frame(np.full(len(r), float(M)))
        v = M.reindex(columns=r.sources).to_numpy(dtype=float)
        if domain(self.m)[0] == DAILY:
            start, end = r.spans(_dates(data))
            d = _dates(data).to_numpy()
            rows = pd.DatetimeIndex(M.index).get_indexer(d[np.minimum(start, len(d) - 1)].ravel()).reshape(start.shape)
            ok = (start < end) & (rows >= 0)
            snap = np.where(ok, v[np.maximum(rows, 0), np.arange(v.shape[1])[None, :]], np.nan)
        else:
            snap = M.reindex(index=r.periods, columns=r.sources).to_numpy(dtype=float)
        return _edge_frame(snap[r.period, r.source])

    def _cache_key(self):
        return ("Src", self.rel, self.m._cache_key())


class Prev(Signal):
    """prev(rel, e): the same edge in the source's previous snapshot (0: the source had one without it; missing: none)."""

    def __init__(self, rel: str, e: Signal):
        self.rel, self.e = rel, e

    def _compute(self, data):
        r = relation(data, self.rel)
        v = _edge_values(_inner(self.e, data), r)
        out = np.where(r.prev_row >= 0, v[np.maximum(r.prev_row, 0)], np.where(r.prev_ok, 0.0, np.nan))
        return _edge_frame(out)

    def _cache_key(self):
        return ("Prev", self.rel, self.e._cache_key())


class Over(Signal):
    """over(rel, e, to=, how=): the edges added up, per snapshot (to='source') or per stock and day (to='stock')."""

    def __init__(self, rel: str, e: Signal, to: str = "stock", how: str = "sum"):
        if to not in ("source", "stock"):
            raise ValueError(f"over() adds a relation's edges up to='source' or to='stock', not {to!r}")
        if how not in HOWS:
            raise ValueError(f"over() takes how='sum', 'count' or 'mean', not {how!r}")
        self.rel, self.e, self.to, self.how = rel, e, to, how

    def _compute(self, data):
        r = relation(data, self.rel)
        v = _edge_values(_inner(self.e, data), r).astype(float)
        ok = np.isfinite(v)
        if self.to == "source":
            P, S = len(r.periods), len(r.sources)
            flat = r.period.astype(np.int64) * S + r.source
            tot = np.bincount(flat[ok], weights=v[ok], minlength=P * S).reshape(P, S)
            cnt = np.bincount(flat[ok & (v != 0)], minlength=P * S).reshape(P, S)
            some = np.bincount(flat[ok], minlength=P * S).reshape(P, S) > 0      # a snapshot with no value on any edge: missing
            out = tot if self.how == "sum" else cnt.astype(float) if self.how == "count" else tot / np.where(cnt > 0, cnt, np.nan)
            return pd.DataFrame(np.where(np.isnat(r.known) | ~some, np.nan, out), index=r.periods, columns=r.sources)
        dates = _dates(data)
        T, N = len(dates), len(r.targets)
        start, end = r.spans(dates)
        s, e = start[r.period, r.source], end[r.period, r.source]
        ok &= s < e

        def daily(weights, keep):
            add = np.bincount(s[keep].astype(np.int64) * N + r.target[keep], weights=weights[keep], minlength=(T + 1) * N)
            rem = np.bincount(e[keep].astype(np.int64) * N + r.target[keep], weights=weights[keep], minlength=(T + 1) * N)
            return _running(add.reshape(T + 1, N)[:T], rem.reshape(T + 1, N)[:T])
        tot = daily(v, ok)
        nz = ok & (v != 0)
        cnt = np.rint(daily(np.ones(len(v)), nz))
        tot[cnt == 0] = 0.0                                          # no edge with a value that day: exactly 0, not the
                                                                     # running sum's rounding
        out = tot if self.how == "sum" else cnt if self.how == "count" else tot / np.where(cnt > 0, cnt, np.nan)
        first = start[start < end].min() if (start < end).any() else T
        out[:first] = np.nan                                         # before the relation's first snapshot is known
        from .data import panel
        return pd.DataFrame(out, index=dates, columns=r.targets).reindex(columns=panel(data, "close").columns)

    def _cache_key(self):
        return ("Over", self.rel, self.e._cache_key(), self.to, self.how)


class Known(Signal):
    """known(rel, m): a per-snapshot source value day by day: each source's current snapshot's value."""

    def __init__(self, rel: str, m: Signal):
        self.rel, self.m = rel, m

    def _compute(self, data):
        r = relation(data, self.rel)
        M = _inner(self.m, data).reindex(index=r.periods, columns=r.sources).to_numpy(dtype=float)
        dates = _dates(data)
        T, S = len(dates), len(r.sources)
        start, end = r.spans(dates)
        live = start < end
        cols = np.broadcast_to(np.arange(S)[None, :], start.shape)
        val = np.where(np.isfinite(M), M, 0.0)

        def daily(w, keep):
            add = np.bincount(start[keep].astype(np.int64) * S + cols[keep], weights=w[keep], minlength=(T + 1) * S)
            rem = np.bincount(end[keep].astype(np.int64) * S + cols[keep], weights=w[keep], minlength=(T + 1) * S)
            return _running(add.reshape(T + 1, S)[:T], rem.reshape(T + 1, S)[:T])
        has = np.rint(daily(np.ones(start.shape), live & np.isfinite(M))) > 0
        out = np.where(has, daily(val, live & np.isfinite(M)), np.nan)
        first = start[live].min() if live.any() else T
        return pd.DataFrame(out[first:], index=dates[first:], columns=r.sources)

    def _cache_key(self):
        return ("Known", self.rel, self.m._cache_key())


def edge(rel: str, attr: str) -> Edge:
    """An attribute of each edge of a relation."""
    return Edge(rel, attr)


def dst(rel: str, x) -> Dst:
    """A stock expression on a relation's edges: its value at the end of each snapshot's period."""
    from .operators import _ensure_signal
    return Dst(rel, _ensure_signal(x))


def src(rel: str, m) -> Src:
    """A source expression on its edges."""
    from .operators import _ensure_signal
    return Src(rel, _ensure_signal(m))


def prev(rel: str, e) -> Prev:
    """The same edge in the source's previous snapshot."""
    from .operators import _ensure_signal
    return Prev(rel, _ensure_signal(e))


def over(rel: str, e, to: str = "stock", how: str = "sum") -> Over:
    """A relation's edges added up, per snapshot (to='source') or per stock and day (to='stock')."""
    from .operators import _ensure_signal
    return Over(rel, _ensure_signal(e), to, how)


def known(rel: str, m) -> Known:
    """A per-snapshot source value day by day."""
    from .operators import _ensure_signal
    return Known(rel, _ensure_signal(m))
