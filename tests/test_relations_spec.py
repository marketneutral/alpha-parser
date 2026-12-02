"""The spec "qex relations: generalizing beyond 13F and insider trades", as tests.

tests/fixtures/relations_spec_examples.json was made from the spec's own text (its build_examples.py), which checked
every expected output against the spec's pandas reference. It holds the toy panel, the nine toy relations, every example
of the spec's sections 6 to 11 (an expression and its expected output), the expressions that must be equal, the ones
that must be refused when parsed, the ones 0.25 refused that must now run, and the 77 questions of its section 17.
"""
import io
import json
import os

import numpy as np
import pandas as pd
import pytest

from qex import qex
from qex.domains import domain, require_stock, STOCK, DAILY, EDGE
from qex.relations import Relation

SPEC = json.load(open(os.path.join(os.path.dirname(__file__), "fixtures", "relations_spec_examples.json")))
DATES = pd.bdate_range("2020-01-01", "2020-12-31")
STOCKS = SPEC["panel"]["stocks"]


def _const(by):
    return pd.DataFrame({s: float(by[s]) for s in STOCKS}, index=DATES)


def toy():
    f = SPEC["panel"]["fields"]
    ret = pd.DataFrame(index=DATES, columns=STOCKS, dtype=float)
    for span, by in f["ret"].items():
        a, b = span.split(" to ")
        for s, x in by.items():
            ret.loc[a:b, s] = x
    session = pd.DataFrame({s: np.arange(len(DATES), dtype=float) for s in STOCKS}, index=DATES)
    rels = {name: Relation.from_csv(name, r["csv"], r["source_name"], r["target_name"], r["source_set"])
            for name, r in SPEC["relations"].items()}
    close = _const(f["close"])
    return dict(close=close, price=close, shares=_const(f["shares"]), mcap=_const(f["mcap"]), ret=ret, session=session,
                all=pd.DataFrame("all", index=DATES, columns=STOCKS), relations=rels)


DATA = toy()


def _about(signal):
    d = domain(signal)
    return "stock" if d[0] == STOCK else d[1]


def test_the_13f_loader_gives_the_spec_s_table():
    """Spec section 2, 'The 13F loader, exactly': the lecture's two toy tables become the fixture of section 5."""
    h = pd.read_csv(io.StringIO(SPEC["holds_loader_input"]["holdings_csv"]))
    f = pd.read_csv(io.StringIO(SPEC["holds_loader_input"]["filings_csv"]))
    c = {x.lower(): x for x in h.columns}
    r = Relation.from_frames("holds", h, f, source=c.get("manager", "manager"), period=c.get("quarter", "quarter"),
                             target=[x for x in h.columns if x.lower() in ("stock", "ticker")][0],
                             attrs=["shares", "value"], source_name="manager", source_set="manager")
    want = pd.read_csv(io.StringIO(SPEC["relations"]["holds"]["csv"]), dtype=str, keep_default_na=False)
    got = r.table()
    assert len(got) == len(want) == 22
    for col in ("source", "target", "asof", "known", "until", "prev"):
        assert list(got[col].astype(str)) == list(want[col]), col
    for col in ("shares", "value"):
        assert np.allclose(got[col].to_numpy(float), want[col].astype(float).to_numpy())


@pytest.mark.parametrize("case", SPEC["node_examples"], ids=lambda c: c["id"])
def test_node_examples(case):
    signal = qex(case["expression"])
    assert _about(signal) == case["about"]
    got = signal.evaluate(DATA)
    assert list(map(str, got.columns)) == case["columns"]
    assert got.index.equals(DATES)
    days = pd.to_datetime([r[0] for r in case["rows"]])
    want = pd.DataFrame([[np.nan if x is None else x for x in r[1]] for r in case["rows"]], index=days, columns=got.columns, dtype=float)
    if case["complete"]:                                     # every date a number changes; each row holds until the next
        assert days[0] == DATES[0]
        want = pd.DataFrame(want.to_numpy()[days.searchsorted(DATES, side="right") - 1], index=DATES, columns=got.columns)
        have = got
    else:
        have = got.loc[days]
    a, b = have.to_numpy(float), want.to_numpy(float)
    assert (np.isnan(a) == np.isnan(b)).all(), (case["id"], have[np.isnan(a) != np.isnan(b)].head())
    assert np.allclose(a, b, atol=case["tolerance"] / 2 + 1e-9, rtol=0, equal_nan=True), case["id"]


@pytest.mark.parametrize("case", SPEC["edge_examples"], ids=lambda c: c["id"])
def test_edge_examples(case):
    r = DATA["relations"][case["relation"]]
    for k, (col, expr) in enumerate(case["columns"].items()):
        signal = qex(expr)
        assert domain(signal) == (EDGE, case["relation"])
        got = signal.evaluate(DATA)["e"].to_numpy(float)
        assert len(got) == len(case["rows"]) == len(r)
        want = np.array([np.nan if row[3 + k] is None else row[3 + k] for row in case["rows"]], dtype=float)
        assert [row[1] for row in case["rows"]] == list(r.sources[r.source]) and [row[2] for row in case["rows"]] == list(r.targets[r.target])
        assert np.allclose(got, want, atol=1e-4, rtol=0, equal_nan=True), (case["id"], col)


@pytest.mark.parametrize("case", SPEC["equal"], ids=lambda c: c["id"])
def test_expressions_that_are_equal(case):
    vals = [qex(e).evaluate(DATA) for e in case["expressions"]]
    for v in vals[1:]:
        assert np.allclose(vals[0].to_numpy(float), v.to_numpy(float), equal_nan=True)


@pytest.mark.parametrize("expr", SPEC["refused"], ids=lambda e: e[:60])
def test_refused_when_parsed(expr):
    with pytest.raises(ValueError):
        qex(expr)


def test_refusals_the_reference_could_not_confirm():
    with pytest.raises(ValueError, match="stocks only"):
        qex("group_demean(over(edge('holds', 'value'), to='manager'), 'sector')")
    with pytest.raises(ValueError, match="for each stock"):
        require_stock(qex("over(edge('holds', 'value'), to='manager')"))
    require_stock(qex("over('holds', edge('shares'))"))
    assert set(SPEC["unchecked_refusals"]) == {"group_demean(over(edge('holds', 'value'), to='manager'), 'sector')",
                                               "over(edge('holds', 'value'), to='manager')"}


@pytest.mark.parametrize("expr", SPEC["now_valid"], ids=lambda e: e[:60])
def test_refused_in_0_25_and_valid_now(expr):
    assert isinstance(qex(expr).evaluate(DATA), pd.DataFrame)


@pytest.mark.parametrize("q", SPEC["questions"], ids=lambda q: f"{q['n']:02d} {q['question'][:50]}")
def test_the_77_questions(q):
    """Spec section 17: each parses, evaluates, and is about the set its table names."""
    signal = qex(q["expression"])
    assert _about(signal) == q["about"]
    out = signal.evaluate(DATA)
    assert isinstance(out, pd.DataFrame) and out.index.equals(DATES)
    want = STOCKS if q["about"] == "stock" else None
    if want:
        assert list(out.columns) == want


def test_there_are_77_questions():
    assert [q["n"] for q in SPEC["questions"]] == list(range(1, 78))


# --- the spec's section 15, C: identities that hold on any data -----------------------------------------------------

STAKE = "edge('holds', 'shares') / dst(field('shares'))"
E_AND_C = [("holds", STAKE, "edge('shares') > 0"), ("holds", "edge('holds', 'value')", "prev(edge('shares')) == 0"),
           ("trades", "edge('trades', 'value')", "edge('buy')"), ("estimates", "edge('estimates', 'eps')", "edge('rating') > 0")]


def _same(a, b, where=None):
    x, y = qex(a).evaluate(DATA).to_numpy(float), qex(b).evaluate(DATA).to_numpy(float)
    if where is not None:
        keep = where(x, y)
        x, y = x[keep], y[keep]
    assert np.allclose(x, y, atol=1e-9, equal_nan=True), (a, b)


@pytest.mark.parametrize("rel,e,c", E_AND_C)
@pytest.mark.parametrize("to", ["target", "source"])
def test_identities_1_to_3(rel, e, c, to):
    _same(f"over('{rel}', {e}, to='{to}', where={c})", f"over('{rel}', ({e}) * ({c}), to='{to}')",
          where=lambda x, y: ~(np.isnan(x) ^ np.isnan(y)))        # a source's sum over no edge is missing, of zeros 0
    _same(f"over('{rel}', {c}, to='{to}')", f"over('{rel}', {c}, to='{to}', how='count')", where=lambda x, y: ~np.isnan(x))
    _same(f"over('{rel}', {e}, to='{to}', how='mean')", f"over('{rel}', {e}, to='{to}') / over('{rel}', 1, to='{to}')",
          where=lambda x, y: ~np.isnan(x))


@pytest.mark.parametrize("n", [5, 21, 63])
def test_identity_4_a_window_is_a_rolling_sum_where_edges_never_end(n):
    e = "edge('value') * (edge('buy') - edge('sell'))"
    w = qex(f"over('trades', {e}, window={n})").evaluate(DATA)
    one = qex(f"over('trades', {e}, window=1)").evaluate(DATA)
    first = one.notna().any(axis=1).idxmax()
    roll = one.fillna(0).rolling(n, min_periods=1).sum().loc[first:]
    assert np.allclose(w.loc[first:].to_numpy(), roll.to_numpy())


def test_identity_5_at_now_is_redundant_on_one_side():
    _same("over('holds', edge('shares') * dst(field('ret'), at='now'))", "over('holds', edge('shares')) * field('ret')")
    m = "rank(over(edge('holds', 'value'), to='manager'))"
    _same(f"over('holds', edge('value') * src({m}, at='now'), to='manager')", f"over('holds', edge('value'), to='manager') * {m}")


def test_identity_6_two_steps_back_is_prev_of_prev():
    a = qex("prev('holds', edge('value'), 2)").evaluate(DATA)["e"].to_numpy()
    b = qex("prev('holds', prev(edge('value')))").evaluate(DATA)["e"].to_numpy()
    assert np.allclose(a, b, equal_nan=True)
    _same("prev('holds', over(edge('value'), to='manager'), 2)", "prev('holds', prev(over(edge('value'), to='manager')))")
    _same("over('holds', prev(edge('value') * dst(field('ret'), at='now'), 2), to='manager')",
          "over('holds', prev(prev(edge('value') * dst(field('ret'), at='now'))), to='manager')")


def test_identity_7_one_filing_back_from_the_edges_or_from_the_manager():
    _same("prev('holds', over(edge('value'), to='manager'))", "over('holds', prev(edge('value')), to='manager')")


# --- the spec's section 15, D: no look-ahead -------------------------------------------------------------------------

CROWDING = """let stake  = edge('shares') / dst(field('shares')),
    val    = edge('value'),
    book   = over(val, to='manager'),
    w      = val / src(book),
    hhi    = over(w ** 2, to='manager'),
    traded = over(abs(stake - prev(stake)) * dst(field('mcap')), to='manager'),
    turn1  = traded / ((book + prev(book)) / 2),
    turn   = (turn1 + prev(turn1) + prev(turn1, 2) + prev(turn1, 3)) / 4,
    cw     = field('mcap') / sqrt(group_sum(field('mcap') ** 2, 'all')),
    sim    = over(w * dst(cw), to='manager') / sqrt(hhi),
    pt = rank(turn), ph = rank(hhi), ps = rank(sim),
    indexer = ((pt <= 1 / 3) & (ph <= 1 / 3)) | (ps >= 0.8),
    weight  = where(indexer, 0, pt ** 3 * ph),
    raw     = over('holds', min(stake, 0.05) * src(weight))
in raw"""


def _cut(r, day):
    """The relation as it was known on a date: no edge that became known after it, no until after it."""
    from qex.relations import _NEVER, _NONE
    d = int(np.datetime64(day, "D").astype(np.int64))
    keep = np.flatnonzero(r.known <= d)
    new = np.full(len(r), _NONE, dtype=np.int64)
    new[keep] = np.arange(len(keep))
    prev = np.where(r.prev[keep] >= 0, new[np.maximum(r.prev[keep], 0)], r.prev[keep])
    assert (prev != _NONE).sum() == (r.prev[keep] != _NONE).sum()      # a prev never names an edge known later
    until = np.where(r.until[keep] > d, _NEVER, r.until[keep])
    return Relation(r.name, r.sources, r.targets, r.source[keep], r.target[keep], r.asof[keep], r.known[keep], until,
                    prev, {k: v[keep] for k, v in r.attrs.items()}, r.source_name, r.target_name, r.source_set)


@pytest.mark.parametrize("day", ["2020-02-10", "2020-04-20", "2020-06-01", "2020-08-03", "2020-08-17", "2020-11-02"])
def test_nothing_known_after_a_date_changes_a_number_on_or_before_it(day):
    """The cut test: remove every edge that became known after the date and empty every until after it. No output on
    or before the date may change. On the 77 questions and the crowding score."""
    cut = dict(DATA, relations={k: _cut(r, day) for k, r in DATA["relations"].items()})
    for expr in [q["expression"] for q in SPEC["questions"]] + [CROWDING]:
        a = qex(expr).evaluate(DATA).loc[:day]
        b = qex(expr).evaluate(cut).loc[:day]
        b = b.reindex(columns=a.columns)                              # a source with no edge yet is not in the cut relation
        assert np.allclose(a.to_numpy(float), b.to_numpy(float), equal_nan=True), expr
    DATA["relations"].update({k: Relation.from_csv(k, r["csv"], r["source_name"], r["target_name"], r["source_set"])
                              for k, r in SPEC["relations"].items()})   # the cut relations declared themselves: put back


def test_the_crowding_score_of_section_12_evaluates():
    out = qex(CROWDING).evaluate(DATA)
    assert out.shape == (len(DATES), len(STOCKS)) and domain(qex(CROWDING)) == (STOCK, None)


# --- the loaders ---------------------------------------------------------------------------------------------------

def test_a_13f_that_becomes_known_out_of_order():
    """Spec section 2: a March 13F known after the same manager's June 13F never counts; the June edges have no prev
    and the June 13F gets no closing edges."""
    h = pd.DataFrame([("M", "2020-03-31", "X", 100.0), ("M", "2020-03-31", "Y", 50.0), ("M", "2020-06-30", "X", 80.0)],
                     columns=["manager", "quarter", "ticker", "shares"])
    f = pd.DataFrame([("M", "2020-03-31", "2020-08-24"), ("M", "2020-06-30", "2020-08-17")], columns=["manager", "quarter", "known"])
    t = Relation.from_frames("late", h, f, source="manager", period="quarter", source_name="manager").table()
    march, june = t[t["asof"] == "2020-03-31"], t[t["asof"] == "2020-06-30"]
    assert len(t) == 3 and len(june) == 1                             # no closing edge for Y in June
    assert list(march.until) == ["2020-08-17"] * 2 and list(march.known) == ["2020-08-24"] * 2      # never counts
    assert list(june.prev) == [""]
    data = dict(DATA, relations={"late": Relation.from_frames("late", h, f, source="manager", period="quarter", source_name="manager")})
    own = qex("over('late', edge('shares'))").evaluate(data)
    assert own.loc["2020-08-14", "X"] != own.loc["2020-08-14", "X"] and own.loc["2020-08-17":, "X"].eq(80).all()
    assert own.loc["2020-08-17":, "Y"].eq(0).all()


def test_a_relation_table_is_checked_when_it_is_loaded():
    good = SPEC["relations"]["estimates"]["csv"]
    with pytest.raises(ValueError, match="ids"):
        Relation.from_csv("bad", good.replace("\n0,A1", "\n7,A1", 1), "analyst")
    with pytest.raises(ValueError, match="same source and target"):
        Relation.from_csv("bad", good.replace("2020-04-20,2020-04-20,2020-08-03,2,", "2020-04-20,2020-04-20,2020-08-03,1,"), "analyst")
    with pytest.raises(ValueError, match="known later"):
        Relation.from_csv("bad", good.replace("0,A1,X,2020-01-15,2020-01-15", "0,A1,X,2020-01-15,2020-12-15"), "analyst")
    with pytest.raises(ValueError, match="not numeric"):
        Relation.from_csv("bad", good.replace(",1.00,1", ",high,1"), "analyst")


def test_events_are_the_same_table():
    """0.25's relation of events: asof = known, no until, no prev."""
    ev = pd.DataFrame(dict(source=["ANN", "BOB"], ticker=["X", "X"], known=["2020-02-05", "2020-02-03"], buy=[1.0, 1.0]))
    t = Relation.from_events("ev", ev, source_name="insider").table()
    assert list(t["known"]) == ["2020-02-03", "2020-02-05"] == list(t["asof"]) and set(t["until"]) == {""} and set(t["prev"]) == {""}


# --- messages, charge, and what does not change --------------------------------------------------------------------------

@pytest.mark.parametrize("expr,says", [
    ("known('holds', over(edge('value'), to='manager'))", "known\\(\\.\\.\\.\\) is gone"),
    ("dst('holds', close(), at='then')", "at= is 'edge'"),
    ("over('customers', edge('rev_share'), to='stock')", "both ends of customers are stocks"),
    ("over('holds', edge('shares'), to='fund')", "to= is 'stock' or 'manager'"),
    ("over('holds', edge('shares'), how='biggest')", "how= is one of sum, count, mean, min, max, median, std, sources, targets"),
    ("over('holds', edge('shares'), to='manager', how='sources')", "write how='targets'"),
    ("over('holds', edge('shares'), how='targets')", "write how='sources'"),
    ("over('holds', edge('shares'), window=0)", "whole number of sessions, 1 or more"),
    ("over('holds', edge('shares'), where=close())", "where= takes a value of holds's edges"),
    ("prev('holds', edge('shares'), 0)", "the count is a whole number, 1 or more"),
    ("prev('holds', close())", "prev takes a value of holds's edges or a value about its sources"),
    ("src('ideas', over('holds', edge('holds', 'value'), to='manager'))", "takes a value about ideas's sources"),
    ("edge('holds', 'shares') * edge('trades', 'buy')", "combines edges of holds with edges of trades"),
    ("over('holds', edge('holds', 'value'), to='manager') + over('trades', edge('trades', 'buy'), to='insider', window=5)",
     "combines a value about managers with a value about insiders"),
    ("over('owners', edge('shares'))", "no relation named 'owners'"),
    ("over('holds', edge('price'))", "has no attribute 'price'"),
])
def test_what_each_refusal_says(expr, says):
    with pytest.raises(ValueError, match=says):
        qex(expr)


def test_the_charge_is_one_operator_for_each_function():
    from qex import complexity
    n = lambda e: complexity(qex(e)).operators
    base = n("over('holds', edge('shares') / dst(field('shares')))")
    assert n("over('holds', edge('shares') / dst(field('shares'), at='now'), how='max', window=5)") == base
    assert n("over('holds', prev(edge('shares'), 3) / dst(field('shares')))") == base + 1
    assert n("over('holds', edge('shares') / dst(field('shares')), where=edge('shares') > 0)") == base + 2   # edge and >


def test_a_value_read_today_is_never_a_table():
    with pytest.raises(ValueError, match="add it up with over"):
        qex("edge('holds', 'shares') * dst(field('ret'), at='now')").evaluate(DATA)


def test_an_expression_with_no_relation_function_is_untouched():
    s = qex("rank(ts_mean(close() / delay(close(), 5) - 1, 21))")
    assert domain(s) == (STOCK, None)
    assert s._cache_key() == qex("rank(ts_mean(close() / delay(close(), 5) - 1, 21))")._cache_key()
