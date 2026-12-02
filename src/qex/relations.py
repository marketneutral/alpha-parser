"""Relations: expressions over the edges between entities.

Every other qex expression gives a number per date and stock. A relation is a named table of dated edges from a source
(a manager, an insider, an analyst, a stock) to a target (a stock): a manager HOLDS a stock (13F), an insider TRADES
one. It is in the data beside the fields, as data['relations'][name].

THE TABLE. Every relation is one shape, a row per edge:

    source, target   who the edge comes from, and the stock it points at
    asof             the date the edge's facts describe (a 13F's quarter end); known, where there is no such date
    known            the first session on which the edge can be used
    until            the first date on which it no longer counts (none: never)
    prev             the edge this one replaced; or 'zero' (it replaced nothing: the previous value is 0); or none
    attributes       any number of numeric columns

An edge COUNTS on date d when known <= d < until, and, with over(..., window=n), d is one of the n sessions from
known. Nothing that became known after d is used on d. The loader fills the columns (Relation.from_frames for a
dataset of periodic filings such as 13F, Relation.from_events for one of dated events such as insider trades,
Relation.from_table for a table already in this shape); the language never asks which kind of dataset it was.

TWO KINDS OF VALUE. A node value is one number per node per date: a node is a stock, or one of a relation's sources.
A node value on stocks is the ordinary qex value. An edge value is one number per edge.

FIVE FUNCTIONS. `relation` is each one's first argument; it may be left out wherever the expression names it elsewhere.

    edge(relation, attribute)                 an attribute of each edge                                      -> edge
    dst(relation, x, at='edge')               a stock's number on its edges: on the edge's asof (the last session
                                              on or before it), or with at='now' on the date being evaluated  -> edge
    src(relation, m, at='edge')               a source's number on its edges: on the edge's known session, or
                                              with at='now' on the date being evaluated                       -> edge
    prev(relation, v, n=1)                    on an edge value: the same thing on the edge this one replaced,
                                              n steps back (0 where prev is 'zero', missing where it is none)  -> edge
                                              on a source's number: the number as it stood on the last session
                                              before the source's n-th latest update (the dates one of its
                                              edges starts to count: for a manager, its filing days)          -> node
    over(relation, e, to='target', how='sum', where=None, window=None)
                                              the edges that count on each date, added up into each target
                                              (to='target', or the relation's word for it: 'stock') or each
                                              source (to='source', or its word: 'manager')                    -> node

over: an edge takes part at (date, node) when it counts that date, its target (or source) is the node, `where` is
not given or is neither 0 nor missing on it, and `e` is not missing on it. how='sum' (the default), 'count' (the
edges on which e is not 0), 'mean', 'min', 'max', 'median', 'std' (sample), 'sources' (distinct sources with e not
0; to='target' only) or 'targets' (distinct targets; to='source' only). A zero is a number: it takes part in a mean.

What a node with no edge taking part gets. To targets: every stock of the data is there; before the relation's first
known date all are missing; after it sum, count and sources give 0 and the others are missing. To sources: a source
none of whose edges counts that date is missing; otherwise count and targets give 0 and everything else is missing.

A value with at='now' depends on the date: it is never stored. over() works it out date by date on the edges that
count.

Every other operator is unchanged and works inside either kind: arithmetic, comparisons, where and the math functions
number by number; time-series and cross-sectional operators on node values (a manager's number runs along sessions;
rank() ranks the sources that have a number that date). domains.py checks an expression's parts fit when it is parsed.
The cross-sectional universe is the stocks': every part of an expression inside a relation function is computed with
no universe.
"""
import copy
from contextlib import contextmanager
from typing import Dict, Optional

import numpy as np
import pandas as pd

from .signal import Signal
from . import universe as _uni

COL = "e"                                   # an edge value's one column
HOWS = ("sum", "count", "mean", "min", "max", "median", "std", "sources", "targets")
_NEVER = np.iinfo(np.int32).max             # until: never
_NONE, _ZERO = -1, -2                       # prev: no previous value; the previous value is 0


# --- what a relation is called, known when an expression is parsed -------------------------------------------------------

class Meta:
    """A relation's words: what its sources and targets are called (to= accepts them), and the set its sources
    belong to ('stock': they are stocks of the data; relations with the same set share source ids)."""

    def __init__(self, name, source_name="source", target_name="stock", source_set=None, attrs=None):
        self.name, self.source_name, self.target_name = name, source_name, target_name
        self.source_set = source_set or source_name
        self.attrs = None if attrs is None else tuple(sorted(attrs))      # None: not said, so not checked when parsed

    def side(self, to: str) -> str:
        if to == "stock" and self.source_set == "stock":
            raise ValueError(f"over('{self.name}', ..., to='stock'): both ends of {self.name} are stocks: write "
                             f"to='{self.source_name}' or to='{self.target_name}'")
        if to in ("target", self.target_name):
            return "target"
        if to in ("source", self.source_name):
            return "source"
        raise ValueError(f"over('{self.name}', ..., to='{to}'): to= is '{self.target_name}' or '{self.source_name}' "
                         f"(or 'target', 'source')")


_META: Dict[str, Meta] = {}


def declare(name, source_name="source", target_name="stock", source_set=None, attrs=None) -> Meta:
    """Say what a relation's ends are called (and, optionally, its attributes), so that an expression naming it can be
    checked when it is parsed. A Relation declares itself when it is made; a data layer declares the ones it will
    load. An expression that names a relation nobody declared is refused when it is parsed."""
    _META[name] = Meta(name, source_name, target_name, source_set, attrs)
    return _META[name]


def meta(name) -> Optional[Meta]:
    """A declared relation's words. Refused, with the names that are declared, for one that is not."""
    if name is not None and name not in _META:
        raise ValueError(f"no relation named {name!r}: the relations are {', '.join(sorted(_META))}")
    return _META.get(name)


declare("holds", "manager", "stock", "manager")
declare("trades", "insider", "stock", "insider")


def _day(x) -> np.ndarray:
    """Dates as whole days since 1970 (int32); missing is _NEVER."""
    a = pd.to_datetime(pd.Series(list(x) if not isinstance(x, (pd.Series, np.ndarray)) else np.asarray(x).ravel())).to_numpy().astype("datetime64[D]")
    out = a.astype(np.int64)
    out[np.isnat(a)] = _NEVER
    return out.astype(np.int32)


class Relation:
    """A table of dated edges from sources to targets (the module's docstring has the columns).

    sources, targets: the ids at each end (pd.Index). Per edge, in id order: source, target (codes into those), asof,
    known, until (whole days since 1970; until is _NEVER where the edge never ends), prev (the id of the edge it
    replaced, _ZERO, or _NONE) and attrs {name: values}."""

    def __init__(self, name, sources, targets, source, target, asof, known, until, prev, attrs, source_name="source",
                 target_name="stock", source_set=None, dtype=np.float64):
        self.name, self.dtype = name, np.dtype(dtype)               # what edge values are stored in; sums are 64-bit
        self.meta = declare(name, source_name, target_name, source_set, list(attrs))
        self.source_name, self.target_name, self.source_set = source_name, target_name, self.meta.source_set
        self.sources, self.targets = pd.Index(sources), pd.Index(targets)
        self.source = np.asarray(source, dtype=np.int32)
        self.target = np.asarray(target, dtype=np.int32)
        self.asof, self.known, self.until = (np.asarray(x, dtype=np.int32) for x in (asof, known, until))
        self.prev = np.asarray(prev, dtype=np.int32)
        self.attrs = {k: np.asarray(v, dtype=self.dtype) for k, v in attrs.items()}
        n = len(self.source)
        for k, v in dict(target=self.target, asof=self.asof, known=self.known, until=self.until, prev=self.prev,
                         **self.attrs).items():
            if len(v) != n:
                raise ValueError(f"relation {name}: {k} has {len(v):,} rows and source has {n:,}")
        has = self.prev >= 0
        if has.any():
            p = self.prev[has]
            if (p >= n).any() or (self.source[p] != self.source[has]).any() or (self.target[p] != self.target[has]).any():
                raise ValueError(f"relation {name}: a prev names an edge that is not of the same source and target")
            if (self.known[p] > self.known[has]).any():
                raise ValueError(f"relation {name}: a prev names an edge that became known later than the edge itself")
        self._rows = {}

    def __len__(self):
        return len(self.source)

    def side(self, to):
        return self.meta.side(to)

    def dates_of(self, column) -> np.ndarray:
        """asof, known or until as dates (NaT where until is never)."""
        d = getattr(self, column)
        out = d.astype("datetime64[D]")
        if column == "until":
            out[d == _NEVER] = np.datetime64("NaT", "D")
        return out

    def table(self) -> pd.DataFrame:
        """The relation as the table it is: id, source, target, asof, known, until, prev, then the attributes."""
        d = lambda c: pd.Series(self.dates_of(c)).dt.strftime("%Y-%m-%d").fillna("")
        prev = np.where(self.prev >= 0, self.prev.astype(str), np.where(self.prev == _ZERO, "zero", ""))
        return pd.DataFrame({"id": np.arange(len(self)), "source": self.sources[self.source], "target": self.targets[self.target],
                             "asof": d("asof"), "known": d("known"), "until": d("until"), "prev": prev,
                             **{k: v.astype(float) for k, v in self.attrs.items()}})

    # --- the loaders ---------------------------------------------------------------------------------------------

    @classmethod
    def from_table(cls, name, table, source_name="source", target_name="stock", source_set=None):
        """A relation from a table already in the relation's shape: the columns source, target, asof, known, until,
        prev (an id, 'zero', or empty), then the attributes; rows in id order (an id column, if there, is checked)."""
        t = table
        if "id" in t.columns and list(pd.to_numeric(t["id"])) != list(range(len(t))):
            raise ValueError(f"relation {name}: the ids must run from 0 in row order")
        sources = pd.Index(sorted(t["source"].astype(str).unique()))
        targets = pd.Index(sorted(t["target"].astype(str).unique()))
        p = [("" if x is None or x != x else str(x).strip()) for x in t["prev"]]
        prev = np.array([_ZERO if x == "zero" else _NONE if x == "" else int(float(x)) for x in p], dtype=np.int64)
        until = [None if (x is None or x != x or str(x).strip() == "") else x for x in t["until"]]
        cols = [c for c in t.columns if c not in ("id", "source", "target", "asof", "known", "until", "prev")]
        attrs = {}
        for c in cols:
            try:
                attrs[c] = pd.to_numeric(t[c]).to_numpy(float)
            except (ValueError, TypeError):
                raise ValueError(f"relation {name}: the attribute {c} is not numeric")
        return cls(name, sources, targets, sources.get_indexer(t["source"].astype(str)), targets.get_indexer(t["target"].astype(str)),
                   _day(t["asof"]), _day(t["known"]), _day(until), prev, attrs, source_name, target_name, source_set)

    @classmethod
    def from_csv(cls, name, text, source_name="source", target_name="stock", source_set=None):
        import io
        t = pd.read_csv(io.StringIO(text.strip()), dtype=str, keep_default_na=False)
        return cls.from_table(name, t, source_name, target_name, source_set)

    @classmethod
    def from_frames(cls, name, edges, snapshots, source="source", period="period", target="ticker", known="known",
                    attrs=None, stocks=None, stale_days=200, source_name="source", target_name="stock", source_set=None,
                    dtype=np.float32):
        """A relation from a dataset of periodic filings (13F), as a data layer writes it: edges (one row per holding:
        source, period, target and the attribute columns) and snapshots (one row per filing: source, period and the
        session it is known). An edge whose filing is not in `snapshots` is left out; with stocks, so is one to any
        other stock.

        Each edge: asof its period's end; known its filing's; until the earliest known among the same source's filings
        for later periods, or stale_days + 1 days after the period's end, whichever is first; prev the edge of the same
        source and target for the period before, 'zero' where the source filed for the period before without that
        target, and none where it did not (it filed for the period before only if that filing became known on or
        before this one). A closing edge is added, with every attribute 0, for each target in the source's filing for
        the period before and not in this one. Ids are in order of period, source, target."""
        e, f = edges, snapshots
        periods = pd.DatetimeIndex(sorted(pd.to_datetime(f[period].astype(str).unique())))
        sources = pd.Index(sorted(f[source].astype(str).unique()))
        tk = e[target].astype(str)
        targets = pd.Index(sorted(set(tk.unique()) & set(map(str, stocks)))) if stocks is not None else pd.Index(sorted(tk.unique()))
        P, S = len(periods), len(sources)
        K = np.full((P, S), _NEVER, dtype=np.int64)                 # the day each filing is known
        K[periods.get_indexer(pd.to_datetime(f[period].astype(str))), sources.get_indexer(f[source].astype(str))] = _day(f[known])
        q = periods.get_indexer(pd.to_datetime(e[period].astype(str)))
        i = sources.get_indexer(e[source].astype(str))
        s_ = targets.get_indexer(tk)
        ok = (q >= 0) & (i >= 0) & (s_ >= 0)
        ok[ok] = K[q[ok], i[ok]] != _NEVER
        cols = list(attrs) if attrs is not None else [c for c in e.columns if c not in (source, period, target)]
        h = pd.DataFrame({"q": q[ok], "i": i[ok], "s": s_[ok], **{c: e[c].to_numpy(float)[ok] for c in cols}})
        h = h.groupby(["q", "i", "s"], as_index=False).sum()
        has = K != _NEVER
        prev_ok = np.zeros_like(has)                                 # filed for the period before, known no later
        prev_ok[1:] = has[1:] & has[:-1] & (K[:-1] <= K[1:])
        was = h[["q", "i", "s"]].assign(q=h.q + 1)
        was = was[was.q < P]
        was = was[prev_ok[was.q.to_numpy(), was.i.to_numpy()]]
        gone = was.merge(h[["q", "i", "s"]], on=["q", "i", "s"], how="left", indicator=True)
        gone = gone[gone._merge == "left_only"].drop(columns="_merge").assign(**{c: 0.0 for c in cols})
        h = pd.concat([h, gone], ignore_index=True).sort_values(["q", "i", "s"], kind="stable").reset_index(drop=True)
        q, i, s_ = h.q.to_numpy(np.int64), h.i.to_numpy(np.int64), h.s.to_numpy(np.int64)
        n = len(h)
        qend = periods.to_numpy().astype("datetime64[D]").astype(np.int64)
        later = np.full((P, S), _NEVER, dtype=np.int64)              # the earliest a later period becomes known
        if P > 1:
            later[:-1] = np.minimum.accumulate(K[::-1], axis=0)[::-1][1:]
        until = np.minimum(later, (qend + stale_days + 1)[:, None])
        o = np.lexsort((q, s_, i))                                   # by source, target, period: the edge before
        same = np.zeros(n, bool)
        same[1:] = (i[o][1:] == i[o][:-1]) & (s_[o][1:] == s_[o][:-1]) & (q[o][1:] == q[o][:-1] + 1)
        before = np.full(n, _NONE, dtype=np.int64)
        before[o[1:][same[1:]]] = o[:-1][same[1:]]
        prev = np.where(prev_ok[q, i], np.where(before >= 0, before, _ZERO), _NONE)
        return cls(name, sources, targets, i, s_, qend[q], K[q, i], until[q, i], prev, {c: h[c].to_numpy() for c in cols},
                   source_name, target_name, source_set, dtype)

    @classmethod
    def from_events(cls, name, events, source="source", target="ticker", known="known", attrs=None, stocks=None,
                    source_name="source", target_name="stock", source_set=None, dtype=np.float32):
        """A relation from a dataset of dated events (insider trades): a row per event with its source, its stock, the
        session it is known and the attribute columns. Each edge: asof = known, no until, no prev. With stocks, events
        on any other stock are left out."""
        e = events
        if stocks is not None:
            e = e[e[target].astype(str).isin(set(map(str, stocks)))]
        e = e.sort_values(known, kind="stable")
        sources = pd.Index(sorted(e[source].unique()))
        targets = pd.Index(sorted(e[target].astype(str).unique()))
        cols = list(attrs) if attrs is not None else [c for c in e.columns if c not in (source, target, known)]
        k = _day(e[known].to_numpy())
        n = len(e)
        return cls(name, sources, targets, sources.get_indexer(e[source]), targets.get_indexer(e[target].astype(str)), k, k,
                   np.full(n, _NEVER), np.full(n, _NONE), {c: e[c].to_numpy(float) for c in cols}, source_name,
                   target_name, source_set, dtype)

    # --- on a set of dates -------------------------------------------------------------------------------------

    def rows(self, dates: pd.DatetimeIndex) -> dict:
        """Per edge, on these dates: start, end (it counts on rows start..end-1; start >= end: never), at_asof (the
        last row on or before asof; -1: none), at_known (the row known is; -1: not a date of the data), and age0 (the
        sessions between known and the first date, where known is before it; else 0)."""
        key = (len(dates), dates[0], dates[-1])
        if key not in self._rows:
            d = dates.to_numpy().astype("datetime64[D]").astype(np.int64)
            start = np.searchsorted(d, self.known, side="left").astype(np.int32)
            end = np.searchsorted(d, self.until, side="left").astype(np.int32)
            end = np.where(self.until <= self.known, start, np.maximum(end, start)).astype(np.int32)
            at_asof = (np.searchsorted(d, self.asof, side="right") - 1).astype(np.int32)
            at_known = np.where((start < len(d)) & (d[np.minimum(start, len(d) - 1)] == self.known), start, -1).astype(np.int32)
            early = self.known < d[0]
            age0 = np.zeros(len(self), np.int32)
            if early.any():                                          # sessions before the data: weekdays
                age0[early] = np.busday_count(self.known[early].astype("datetime64[D]"), d[0].astype("datetime64[D]"))
            self._rows = {key: dict(start=start, end=end, at_asof=at_asof, at_known=at_known, age0=age0)}
        return self._rows[key]

    def span(self, dates, window=None):
        """(start, end) rows each edge counts on, with a window of sessions from known."""
        r = self.rows(dates)
        if window is None:
            return r["start"], r["end"]
        return r["start"], np.maximum(np.minimum(r["end"], r["start"] - r["age0"] + window), r["start"]).astype(np.int32)

    def columns_of(self, which: str, cols: pd.Index) -> np.ndarray:
        """Per edge: its target's (or source's) column among the data's stocks (-1: not a stock of the data)."""
        ids, codes = (self.targets, self.target) if which == "target" else (self.sources, self.source)
        return cols.get_indexer(ids)[codes]


class Events:
    """0.25's name for a relation of dated events. It is the same table: Relation.from_events."""

    def __new__(cls, name, sources, targets, source, target, known, attrs, start=None, source_name="source"):
        k = _day(np.asarray(known))
        o = np.argsort(k, kind="stable")
        n = len(k)
        return Relation(name, sources, targets, np.asarray(source)[o], np.asarray(target)[o], k[o], k[o],
                        np.full(n, _NEVER), np.full(n, _NONE), {a: np.asarray(v)[o] for a, v in attrs.items()},
                        source_name=source_name, dtype=np.float32)

    @staticmethod
    def from_frame(name, events, source="source", target="ticker", known="known", attrs=None, stocks=None, start=None,
                   source_name="source"):
        return Relation.from_events(name, events, source, target, known, attrs, stocks, source_name)


def relation(data, name) -> Relation:
    if name is None:
        raise ValueError("this expression's relation is not named: name it once, as over('holds', ...), and parse it "
                         "with qex() (or call relations.bind on a signal built in Python)")
    try:
        rels = data["relations"]
    except Exception:
        rels = None
    if not rels or name not in rels:
        raise ValueError(f"no relation named {name!r} in the data: data['relations'] has "
                         f"{', '.join(sorted(rels)) if rels else 'none'}")
    return rels[name]


# --- helpers ---------------------------------------------------------------------------------------------------------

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


def _stocks(data) -> pd.Index:
    from .data import panel
    return panel(data, "close").columns


def _edge_frame(values, r) -> pd.DataFrame:
    return pd.DataFrame({COL: np.asarray(values, dtype=r.dtype)})


def _edge_values(frame, rel) -> np.ndarray:
    """An edge expression's values, one per edge (a constant is the same on every edge)."""
    if isinstance(frame, pd.DataFrame):
        v = frame[COL].to_numpy() if COL in frame else frame.iloc[:, 0].to_numpy()
        if len(v) != len(rel):
            raise ValueError(f"an edge value of {rel.name} has {len(rel):,} rows, not {len(v):,}: it is not about its edges")
        return v
    return np.full(len(rel), float(frame), dtype=rel.dtype)


def _node_array(signal, data, dates, columns) -> np.ndarray:
    """A node expression's values on these dates and columns, as an array (a constant is that number everywhere)."""
    X = _inner(signal, data)
    if not isinstance(X, pd.DataFrame):
        return np.full((len(dates), len(columns)), float(X))
    if not X.index.equals(dates):
        X = X.reindex(index=dates)
    if not X.columns.equals(columns):
        X = X.reindex(columns=columns)
    return X.to_numpy(dtype=float)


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


def _truth(a) -> np.ndarray:
    a = np.asarray(a, dtype=float)
    return (a != 0) & ~np.isnan(a)


class _Given(Signal):
    """A value already worked out, standing in for the expression that gave it."""

    def __init__(self, value):
        self.value = value

    def evaluate(self, data):
        return self.value

    def _compute(self, data):
        return self.value

    def _cache_key(self):
        return ("Given", id(self))


def _dated(s) -> bool:
    """Does this edge expression depend on the date being evaluated (is a dst or src with at='now' in it)?"""
    from .missing import children
    if not isinstance(s, Signal):
        return False
    if isinstance(s, (Dst, Src)):
        return s.at == "now"
    if isinstance(s, (Edge, Over)):
        return False
    if isinstance(s, Prev):
        return _dated(s.v)
    return any(_dated(c) for c in children(s))


def _sources_of(r: Relation, data):
    """(the columns of a value about r's sources, each edge's column among them)."""
    if r.source_set == "stock":
        cols = _stocks(data)
        return cols, r.columns_of("source", cols)
    return r.sources, r.source


class _Day:
    """Edge expressions on the edges `ids`, on one date: dated parts read the nodes' numbers that date, fixed parts are
    worked out once on every edge and read from there."""

    def __init__(self, data, r: Relation):
        self.data, self.r, self.dates, self.memo = data, r, _dates(data), {}

    def fixed(self, s):
        if id(s) not in self.memo:
            v = _inner(s, self.data)
            self.memo[id(s)] = _edge_values(v, self.r) if isinstance(v, pd.DataFrame) else float(v)
        return self.memo[id(s)]

    def nodes(self, s):
        if id(s) not in self.memo:
            if isinstance(s, Dst):
                cols = _stocks(self.data)
                self.memo[id(s)] = (_node_array(s.x, self.data, self.dates, cols), self.r.columns_of("target", cols))
            else:
                cols, col = _sources_of(self.r, self.data)
                self.memo[id(s)] = (_node_array(s.m, self.data, self.dates, cols), col)
        return self.memo[id(s)]

    def values(self, s, ids, t) -> np.ndarray:
        if not isinstance(s, Signal):
            return np.full(len(ids), float(s))
        if not _dated(s):
            v = self.fixed(s)
            return np.full(len(ids), v) if isinstance(v, float) else v[ids].astype(float)
        if isinstance(s, (Dst, Src)):
            arr, col = self.nodes(s)
            c = col[ids]
            return np.where(c >= 0, arr[t, np.maximum(c, 0)], np.nan)
        if isinstance(s, Prev):                                      # the replaced edge, with today's node values
            p = np.asarray(ids, dtype=np.int64)
            zero = np.zeros(len(p), bool)
            for _ in range(s.n):
                q = np.where(p >= 0, self.r.prev[np.maximum(p, 0)], _NONE)
                zero |= q == _ZERO                                   # the first step with no edge decides: 0, or missing
                p = np.where(q >= 0, q, -1)
            out = np.full(len(p), np.nan)
            ok = p >= 0
            if ok.any():
                out[ok] = self.values(s.v, p[ok], t)
            out[zero] = 0.0
            return out
        node = copy.copy(s)                                          # any other operator: on its parts' values
        for k, v in vars(s).items():
            if isinstance(v, Signal):
                setattr(node, k, _Given(self._frame(v, ids, t)))
            elif isinstance(v, (list, tuple)) and any(isinstance(x, Signal) for x in v):
                setattr(node, k, type(v)(_Given(self._frame(x, ids, t)) if isinstance(x, Signal) else x for x in v))
        out = node._compute(self.data)
        return out[COL].to_numpy(dtype=float) if isinstance(out, pd.DataFrame) else np.full(len(ids), float(out))

    def _frame(self, s, ids, t):
        from .operators import Constant, NoneValue
        if isinstance(s, (Constant, NoneValue)):
            return _inner(s, self.data)
        return pd.DataFrame({COL: self.values(s, ids, t)})


def _prev_chain(r: Relation, v: np.ndarray, n: int) -> np.ndarray:
    for _ in range(n):
        v = np.where(r.prev >= 0, v[np.maximum(r.prev, 0)], np.where(r.prev == _ZERO, 0.0, np.nan)).astype(v.dtype)
    return v


def _stat(how, node, vals, other, N, M):
    """One date: the edges taking part have these nodes, values and other ends. Per node: (the statistic, nan where no
    edge takes part; the number taking part)."""
    n = np.bincount(node, minlength=N)
    some = n > 0
    out = np.full(N, np.nan)
    if how in ("sum", "mean"):
        tot = np.bincount(node, weights=vals, minlength=N)
        out[some] = tot[some] if how == "sum" else tot[some] / n[some]
    elif how == "count":
        out[some] = np.bincount(node[vals != 0], minlength=N)[some]
    elif how in ("sources", "targets"):
        nz = vals != 0
        pairs = np.unique(node[nz].astype(np.int64) * M + other[nz])
        out[some] = np.bincount(pairs // M, minlength=N)[some]
    elif how in ("min", "max"):
        acc = np.full(N, np.inf if how == "min" else -np.inf)
        (np.minimum if how == "min" else np.maximum).at(acc, node, vals)
        out[some] = acc[some]
    elif how == "std":
        mean = np.bincount(node, weights=vals, minlength=N) / np.maximum(n, 1)
        ss = np.bincount(node, weights=(vals - mean[node]) ** 2, minlength=N)
        two = n > 1
        out[two] = np.sqrt(ss[two] / (n[two] - 1))
    elif how == "median":
        v = vals[np.lexsort((vals, node))]
        first = np.concatenate([[0], np.cumsum(n)[:-1]])
        lo, hi = first + (n - 1) // 2, first + n // 2
        out[some] = (v[lo[some]] + v[hi[some]]) / 2
    return out, n


# --- the five functions ----------------------------------------------------------------------------------------------

class Edge(Signal):
    """edge(relation, attribute): an attribute of each edge."""

    def __init__(self, rel: Optional[str], attr: str):
        self.rel, self.attr = rel, attr

    def _label(self, label):
        return f"edge('{self.attr}')"

    def _compute(self, data):
        r = relation(data, self.rel)
        if self.attr not in r.attrs:
            raise ValueError(f"the relation {self.rel} has no attribute {self.attr!r}: it has {', '.join(sorted(r.attrs))}")
        return _edge_frame(r.attrs[self.attr], r)

    def _cache_key(self):
        return ("Edge", self.rel, self.attr)


def _check_at(name, rel, at):
    if at not in ("edge", "now"):
        raise ValueError(f"{name}({(repr(rel) + ', ') if rel else ''}..., at={at!r}): at= is 'edge' (the edge's own "
                         f"date, the default) or 'now' (the day being evaluated)")


def _not_stored():
    return ValueError("a value read with at='now' changes with the date and is not a table on its own: add it up "
                      "with over()")


class Dst(Signal):
    """dst(relation, x, at=): a stock's number on its edges, on the edge's asof or (at='now') on the evaluation date."""

    def __init__(self, rel: str, x: Signal, at: str = "edge"):
        _check_at("dst", rel, at)
        self.rel, self.x, self.at = rel, x, at

    def _label(self, label):
        return f"dst({label(self.x)}" + (", at='now')" if self.at == "now" else ")")

    def _compute(self, data):
        if self.at == "now":
            raise _not_stored()
        r = relation(data, self.rel)
        dates, cols = _dates(data), _stocks(data)
        v = _node_array(self.x, data, dates, cols)
        row, col = r.rows(dates)["at_asof"], r.columns_of("target", cols)
        ok = (row >= 0) & (col >= 0)
        return _edge_frame(np.where(ok, v[np.maximum(row, 0), np.maximum(col, 0)], np.nan), r)

    def _cache_key(self):
        return ("Dst", self.rel, self.at, self.x._cache_key())


class Src(Signal):
    """src(relation, m, at=): a source's number on its edges, on the edge's known session or (at='now') on the
    evaluation date."""

    def __init__(self, rel: str, m: Signal, at: str = "edge"):
        _check_at("src", rel, at)
        self.rel, self.m, self.at = rel, m, at

    def _label(self, label):
        return f"src({label(self.m)}" + (", at='now')" if self.at == "now" else ")")

    def _compute(self, data):
        if self.at == "now":
            raise _not_stored()
        r = relation(data, self.rel)
        dates = _dates(data)
        cols, col = _sources_of(r, data)
        v = _node_array(self.m, data, dates, cols)
        row = r.rows(dates)["at_known"]
        ok = (row >= 0) & (col >= 0)
        return _edge_frame(np.where(ok, v[np.maximum(row, 0), np.maximum(col, 0)], np.nan), r)

    def _cache_key(self):
        return ("Src", self.rel, self.at, self.m._cache_key())


class Prev(Signal):
    """prev(relation, v, n): n filings back. On an edge value, the same thing on the edge this one replaced. On a
    source's number, the number on the last session before the source's n-th latest update."""

    def __init__(self, rel: str, v: Signal, n: int = 1):
        if isinstance(n, bool) or not isinstance(n, (int, float)) or float(n) != int(n) or n < 1:
            raise ValueError(f"prev(..., {n!r}): the count is a whole number, 1 or more")
        self.rel, self.v, self.n = rel, v, int(n)

    @property
    def e(self):                                                     # 0.25's name for its argument
        return self.v

    def _label(self, label):
        return f"prev({label(self.v)}" + (f", {self.n})" if self.n != 1 else ")")

    def on_nodes(self) -> bool:
        from .domains import kind_of, EDGE, ANY
        return kind_of(self.v)[0] not in (EDGE, ANY)

    def _compute(self, data):
        r = relation(data, self.rel)
        if not self.on_nodes():
            if _dated(self.v):
                raise _not_stored()
            return _edge_frame(_prev_chain(r, _edge_values(_inner(self.v, data), r), self.n), r)
        dates = _dates(data)
        T = len(dates)
        cols, col = _sources_of(r, data)
        v = _node_array(self.v, data, dates, cols)
        start = r.rows(dates)["start"]
        can = (r.until > r.known) & (col >= 0) & (start < T)        # an edge that never counts makes no update
        S = len(cols)
        last = np.full((T, S), -1, dtype=np.int32)                   # the row of the latest update on or before each date
        last[start[can], col[can]] = start[can]
        last = np.maximum.accumulate(last, axis=0)
        c = np.broadcast_to(np.arange(S)[None, :], (T, S))
        cur = last
        for _ in range(self.n - 1):                                  # the update before that one, n - 1 times
            cur = np.where(cur >= 1, last[np.maximum(cur - 1, 0), c], -1)
        out = np.where(cur >= 1, v[np.maximum(cur - 1, 0), c], np.nan)
        return pd.DataFrame(out, index=dates, columns=cols)

    def _cache_key(self):
        return ("Prev", self.rel, self.n, self.v._cache_key())


class Over(Signal):
    """over(relation, e, to=, how=, where=, window=): the edges that count each date, added up into each target or
    source."""

    def __init__(self, rel: str, e: Signal, to: str = "target", how: str = "sum", where: Optional[Signal] = None,
                 window: Optional[int] = None):
        if not isinstance(to, str):
            raise ValueError("over()'s to= is 'target' or 'source', or the relation's own word for them ('stock', 'manager')")
        if how not in HOWS:
            raise ValueError(f"how={how!r}: how= is one of {', '.join(HOWS)}")
        if window is not None and (isinstance(window, bool) or not isinstance(window, int) or window < 1):
            raise ValueError(f"window={window!r}: window= is a whole number of sessions, 1 or more")
        self.rel, self.e, self.to, self.how, self.where, self.window = rel, e, to, how, where, window

    def side(self) -> str:
        return meta(self.rel).side(self.to)

    def _label(self, label):
        opts = ([f"to='{self.to}'"] if self.to not in ("target", "stock") else []) + ([f"how='{self.how}'"] if self.how != "sum" else [])
        opts += [f"where={label(self.where)}"] if self.where is not None else []
        opts += [f"window={self.window}"] if self.window is not None else []
        return f"over({', '.join([repr(self.rel), label(self.e)] + opts)})"

    def _compute(self, data):
        r = relation(data, self.rel)
        side, how = r.side(self.to), self.how
        _check_how(how, side, self.to)
        dates, stocks = _dates(data), _stocks(data)
        T = len(dates)
        if side == "target":
            cols, node, other, M = stocks, r.columns_of("target", stocks), r.source, len(r.sources)
        else:
            cols, node = _sources_of(r, data)
            other, M = r.target, len(r.targets)
        N = len(cols)
        start, end = r.span(dates, self.window)
        live = (start < end) & (node >= 0) & (start < T)
        dated = _dated(self.e) or _dated(self.where)
        if not dated and how in ("sum", "count", "mean", "sources", "targets"):
            out, part, active = self._fixed(data, r, node, other, start, end, live, T, N, M)
        else:
            out, part, active = self._by_day(data, r, node, other, start, end, live, T, N, M, dated)
        zero = ("sum", "count", "sources") if side == "target" else ("count", "targets")
        out = np.where(part > 0, out, 0.0 if how in zero else np.nan)
        if side == "target":
            d = dates.to_numpy().astype("datetime64[D]").astype(np.int64)
            first = np.searchsorted(d, r.known.min(), side="left") if len(r) else T
            out[:first] = np.nan                                     # missing before the relation's first known date
        else:
            out = np.where(active > 0, out, np.nan)                  # a source none of whose edges counts: missing
        return pd.DataFrame(out, index=dates, columns=cols)

    def _fixed(self, data, r, node, other, start, end, live, T, N, M):
        """Edge values that do not change: an edge comes in on its start and goes out on its end; a running total."""
        v = _edge_values(_inner(self.e, data), r).astype(float)
        take = live & np.isfinite(v)
        if self.where is not None:
            take &= _truth(_edge_values(_inner(self.where, data), r))

        def moves(keep, weights=None):
            w = None if weights is None else weights[keep]
            add = np.bincount(start[keep].astype(np.int64) * N + node[keep], weights=w, minlength=(T + 1) * N)
            rem = np.bincount(end[keep].astype(np.int64) * N + node[keep], weights=w, minlength=(T + 1) * N)
            return add.reshape(T + 1, N)[:T], rem.reshape(T + 1, N)[:T]

        def count(keep):
            add, rem = moves(keep)
            return np.cumsum(add - rem, axis=0)
        part = count(take)
        active = count(live)
        how = self.how
        if how in ("sum", "mean"):
            out = _running(*moves(take, v))
            out[count(take & (v != 0)) == 0] = 0.0                   # no edge with a number other than 0: exactly 0, not
            if how == "mean":                                        # the running sum's rounding
                out = out / np.where(part > 0, part, 1)
        elif how == "count":
            out = count(take & (v != 0)).astype(float)
        else:                                                        # distinct other ends: a pair counts once while any
            idx = np.flatnonzero(take & (v != 0))                    # of its edges does: merge each pair's cover
            idx = idx[np.lexsort((start[idx], other[idx], node[idx]))]
            nd, a, b = node[idx].astype(np.int64), start[idx].astype(np.int64), end[idx].astype(np.int64)
            out = np.zeros((T, N))
            if len(idx):
                pair = nd * M + other[idx]
                newp = np.ones(len(idx), bool)
                newp[1:] = pair[1:] != pair[:-1]
                grp = np.cumsum(newp) - 1
                big = T + 2
                reach = np.maximum.accumulate(b + grp * big) - grp * big     # the furthest end so far within the pair
                new = newp.copy()
                new[1:] |= a[1:] >= reach[:-1]                               # a gap: the pair stops counting, then starts again
                firsts = np.flatnonzero(new)
                ends = np.zeros(len(firsts), np.int64)
                np.maximum.at(ends, np.cumsum(new) - 1, b)
                add = np.bincount(a[firsts] * N + nd[firsts], minlength=(T + 1) * N).reshape(T + 1, N)[:T]
                rem = np.bincount(ends * N + nd[firsts], minlength=(T + 1) * N).reshape(T + 1, N)[:T]
                out = np.cumsum(add - rem, axis=0).astype(float)
        return out, part, active

    def _by_day(self, data, r, node, other, start, end, live, T, N, M, dated):
        """Date by date on the edges that count: for a value that changes with the date, and for min, max, median and
        std. Where nothing can have changed since the date before, that date's numbers are carried."""
        day = _Day(data, r)
        ids = np.flatnonzero(live)
        ids = ids[np.argsort(start[ids], kind="stable")]
        at = np.searchsorted(start[ids], np.arange(T + 1), side="left")
        out = np.full((T, N), np.nan)
        part = np.zeros((T, N), np.int64)
        active = np.zeros((T, N), np.int64)
        cur = np.zeros(0, np.int64)
        for t in range(T):
            gone = end[cur] <= t
            new = ids[at[t]:at[t + 1]]
            if not dated and t and not gone.any() and not len(new):
                out[t], part[t], active[t] = out[t - 1], part[t - 1], active[t - 1]
                continue
            cur = np.concatenate([cur[~gone], new])
            if not len(cur):
                continue
            active[t] = np.bincount(node[cur], minlength=N)
            v = day.values(self.e, cur, t)
            take = np.isfinite(v)
            if self.where is not None:
                take &= _truth(day.values(self.where, cur, t))
            c = cur[take]
            out[t], part[t] = _stat(self.how, node[c], v[take], other[c], N, M)
        return out, part, active

    def _cache_key(self):
        return ("Over", self.rel, self.to, self.how, self.window, self.e._cache_key(),
                None if self.where is None else self.where._cache_key())


def _check_how(how, side, to):
    if how == "sources" and side == "source":
        raise ValueError(f"how='sources' counts the distinct sources of each target: with to='{to}' write how='targets'")
    if how == "targets" and side == "target":
        raise ValueError(f"how='targets' counts the distinct targets of each source: with to='{to}' write how='sources'")


def _split(args, what):
    """(relation or None, the rest): the relation's name comes first when it is given."""
    args = list(args)
    rel = args.pop(0) if len(args) >= 2 and isinstance(args[0], str) else None
    if len(args) not in what:
        raise ValueError("a relation function takes the relation's name (once in an expression is enough) and then "
                         "its argument, as over('holds', e) or edge('shares')")
    return rel, args


def edge(*args) -> Edge:
    """edge('shares') or edge('holds', 'shares'): an attribute of each edge of a relation."""
    args = list(args)
    if len(args) not in (1, 2) or not all(isinstance(a, str) for a in args):
        raise ValueError("edge() takes an attribute's name, as edge('shares') or edge('holds', 'shares')")
    return Edge(args[0] if len(args) == 2 else None, args[-1])


def _signal(x, name):
    from .operators import _ensure_signal
    if isinstance(x, str):
        raise ValueError(f"{name}() takes an expression, as {name}(x)")
    return _ensure_signal(x)


def dst(*args, at: str = "edge") -> Dst:
    """dst(x): a stock expression on a relation's edges, on each edge's asof; at='now': on the date being evaluated."""
    rel, (x,) = _split(args, (1,))
    return Dst(rel, _signal(x, "dst"), at)


def src(*args, at: str = "edge") -> Src:
    """src(m): a source expression on its edges, on each edge's known session; at='now': on the date being evaluated."""
    rel, (m,) = _split(args, (1,))
    return Src(rel, _signal(m, "src"), at)


def prev(*args) -> Prev:
    """prev(v) or prev(v, n): n filings back, on an edge value or on a source's number."""
    args = list(args)
    rel = args.pop(0) if args and isinstance(args[0], str) else None
    if len(args) not in (1, 2):
        raise ValueError("prev() takes a value and, optionally, a count of filings: prev(e), prev(e, 2), prev('holds', e)")
    return Prev(rel, _signal(args[0], "prev"), args[1] if len(args) == 2 else 1)


def known(*args):
    raise ValueError("known(...) is gone: over(..., to='manager') is already a value for each day. Delete known( ) "
                     "and keep what is inside")


def over(*args, to: str = "target", how: str = "sum", where=None, window: Optional[int] = None) -> Over:
    """over(e) or over('holds', e): a relation's edges that count each date, added up into each target (to='target', or
    the relation's word: 'stock') or each source (to='source', or its word: 'manager')."""
    from .operators import _ensure_signal
    rel, (e,) = _split(args, (1,))
    if isinstance(e, str):
        raise ValueError("over() takes an expression on a relation's edges, as over('holds', edge('shares'))")
    return Over(rel, _ensure_signal(e), to, how, None if where is None else _ensure_signal(where), window)


def bind(signal: Signal) -> Signal:
    """Give every relation function written without a relation the one the expression names. Refused when it names
    none, or names two and leaves some function's unsaid."""
    from .missing import children
    nodes, seen, stack = [], set(), [signal]
    while stack:
        s = stack.pop()
        if id(s) in seen:
            continue
        seen.add(id(s))
        if isinstance(s, (Edge, Dst, Src, Prev, Over)):
            nodes.append(s)
        stack.extend(children(s))
    loose = [s for s in nodes if s.rel is None]
    if not loose:
        return signal
    named = sorted({s.rel for s in nodes if s.rel is not None})
    if not named:
        raise ValueError("this expression uses a relation and does not name it: name it once, as over('holds', ...) "
                         "or edge('holds', 'shares')")
    if len(named) > 1:
        raise ValueError(f"this expression names {' and '.join(named)}: with more than one relation, every relation "
                         f"function says which it is about, as edge('{named[0]}', ...)")
    for s in loose:
        s.rel = named[0]
    return signal
