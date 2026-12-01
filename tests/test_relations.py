"""Relations: edges between sources and stocks (relations.py, domains.py), on a book small enough to do by hand."""
import numpy as np
import pandas as pd
import pytest

from qex import qex, compute_context
from qex.relations import Relation
from qex.domains import domain, STOCK, SNAP, DAILY, EDGE


def make():
    """Two managers, three stocks, three quarters. A files every quarter 10 sessions after it ends; B files Q1 and Q3
    only, 20 sessions after. Shares outstanding 1000 for every stock; prices 10, 20, 40."""
    dates = pd.bdate_range("2020-01-01", "2021-03-31")
    stocks = ["X", "Y", "Z"]
    close = pd.DataFrame(np.tile([10.0, 20.0, 40.0], (len(dates), 1)), index=dates, columns=stocks)
    shares = pd.DataFrame(1000.0, index=dates, columns=stocks)
    periods = pd.DatetimeIndex(["2020-03-31", "2020-06-30", "2020-09-30"])
    book = {("A", 0): {"X": 100, "Y": 50}, ("A", 1): {"X": 100, "Z": 10}, ("A", 2): {"X": 60, "Z": 10},
            ("B", 0): {"X": 200}, ("B", 2): {"Y": 300}}
    src_ids = ["A", "B"]
    lag = {"A": 10, "B": 20}
    known = np.full((3, 2), np.datetime64("NaT"), dtype="datetime64[D]")
    for (m, q) in book:
        known[q, src_ids.index(m)] = dates[dates.searchsorted(periods[q], side="right") + lag[m]].to_datetime64()
    rows = []
    for (m, q), h in book.items():
        gone = {s: 0 for s in book.get((m, q - 1), {}) if s not in h}        # an edge that ended: attributes 0
        for s, n in {**h, **gone}.items():
            rows.append((q, src_ids.index(m), stocks.index(s), n, n * close[s].iloc[0]))
    q, i, s, n, v = map(np.array, zip(*rows))
    rel = Relation("holds", src_ids, stocks, periods, q, i, s, dict(shares=n, value=v), known, source_name="manager")
    return dict(close=close, shares=shares, relations={"holds": rel}), dates, known


def test_existing_expressions_are_untouched():
    data, _, _ = make()
    s = qex("rank(-returns(5))")
    assert domain(s) == (STOCK, None)
    assert s._cache_key() == qex("rank(-returns(5))")._cache_key()


def test_over_to_stock_is_point_in_time():
    data, dates, known = make()
    with compute_context():
        own = qex("over('holds', edge('shares') / dst(field('shares')))").evaluate(data)
        n = qex("over('holds', edge('shares') > 0, how='count')").evaluate(data)
    a0, b0, a1, a2, b2 = (pd.Timestamp(known[q, i]) for q, i in ((0, 0), (0, 1), (1, 0), (2, 0), (2, 1)))
    before = dates[dates < a0]
    assert own.loc[before].isna().all().all()                       # nothing is known before the first filing
    assert own.loc[a0, "X"] == pytest.approx(0.1) and own.loc[a0, "Y"] == pytest.approx(0.05)
    assert own.loc[b0, "X"] == pytest.approx(0.3) and n.loc[b0, "X"] == 2    # B's Q1 from the day it is known
    assert own.loc[a1, "Y"] == pytest.approx(0) and own.loc[a1, "Z"] == pytest.approx(0.01)   # A's Q2: Y sold
    assert own.loc[a1, "X"] == pytest.approx(0.3)                   # B filed no Q2: its Q1 still counts
    day_before = dates[dates.get_loc(a1) - 1]
    assert own.loc[day_before, "Y"] == pytest.approx(0.05)          # and not a day early
    stale = pd.Timestamp("2020-03-31") + pd.Timedelta(days=200)     # B's Q1 goes stale before its Q3 is known
    gap = dates[(dates > stale) & (dates < b2)]
    assert len(gap) and np.allclose(own.loc[gap, "X"], 0.06) and (n.loc[gap, "X"] == 1).all()
    assert own.loc[b2, "Y"] == pytest.approx(0.3)


def test_over_to_source_and_prev():
    data, _, _ = make()
    with compute_context():
        book = qex("over('holds', edge('value'), to='manager')").evaluate(data)
        hhi = qex("let val = edge('value'), w = val / src(over(val, to='manager')) "
                  "in over('holds', w ** 2, to='manager')").evaluate(data)
        traded = qex("let n = edge('shares') in over('holds', abs(n - prev(n)) * dst(close()), to='manager')").evaluate(data)
    assert book.loc["2020-03-31", "A"] == 2000 and book.loc["2020-06-30", "A"] == 1400
    assert np.isnan(book.loc["2020-06-30", "B"])                    # no snapshot: missing, not 0
    assert hhi.loc["2020-03-31", "A"] == pytest.approx(0.5) and hhi.loc["2020-03-31", "B"] == pytest.approx(1)
    assert np.isnan(traded.loc["2020-03-31", "A"])                  # no previous snapshot
    assert traded.loc["2020-06-30", "A"] == pytest.approx(50 * 20 + 10 * 40)   # sold all of Y, bought Z
    assert traded.loc["2020-09-30", "A"] == pytest.approx(40 * 10)
    assert np.isnan(traded.loc["2020-09-30", "B"])                  # B's previous period was not filed


def test_rank_across_sources_needs_known():
    data, dates, known = make()
    book = "over('holds', edge('value'), to='manager')"
    with pytest.raises(ValueError, match="known"):
        qex(f"rank({book})")
    s = qex(f"over(edge('shares') * src(rank(known({book}))))")
    assert domain(s) == (STOCK, None)
    with compute_context():
        daily = qex(f"known({book})").evaluate(data)
        out = s.evaluate(data)
    a0, b0 = pd.Timestamp(known[0, 0]), pd.Timestamp(known[0, 1])
    assert daily.loc[a0, "A"] == 2000 and np.isnan(daily.loc[a0, "B"]) and daily.loc[b0, "B"] == 2000
    # A's Q1 was ranked the day it was known, alone (rank 1 of 1 = 1.0... whatever rank gives one name), and keeps it
    alone = qex("rank(close())").evaluate({"close": data["close"][["X"]]}).iloc[0, 0]
    assert out.loc[a0, "X"] == pytest.approx(100 * alone)


def test_domains_are_checked_when_parsed():
    assert domain(qex("edge('holds', 'shares')")) == (EDGE, "holds")
    assert domain(qex("over('holds', edge('holds', 'shares'), to='source')")) == (SNAP, "holds")
    assert domain(qex("known(over('holds', edge('shares'), to='source'))")) == (DAILY, "holds")
    assert domain(qex("over('holds', edge('holds', 'shares') * (1 / 3), to='source') <= 1 / 3")) == (SNAP, "holds")
    for bad, word in [("edge('holds', 'shares') + close()", "combines"),
                      ("ts_mean(edge('holds', 'shares'), 4)", "prev"),
                      ("rank(edge('holds', 'shares'))", "add them up"),
                      ("over('holds', close())", "edges"),
                      ("src('holds', close())", "sources"),
                      ("dst('holds', edge('shares'))", "stock expression")]:
        with pytest.raises(ValueError, match=word):
            qex(bad)


def test_the_relation_is_named_once():
    data, _, _ = make()
    long = qex("over('holds', edge('holds', 'shares') / dst('holds', field('shares')))")
    short = qex("let stake = edge('shares') / dst(field('shares')) in over('holds', stake)")
    assert short._cache_key() == long._cache_key()                 # the same expression, and the same cache
    with compute_context():
        assert short.evaluate(data).equals(long.evaluate(data))
    with pytest.raises(ValueError, match="name it once"):
        qex("edge('shares') * 2")
    with pytest.raises(ValueError, match="more than one relation"):
        qex("over('holds', edge('shares')) + over('trades', edge('trades', 'value'))")
    with pytest.raises(ValueError, match="to='manager'"):
        qex("over('holds', edge('shares'), to='stok')").evaluate(data)


def test_a_refusal_reads_as_the_expression_was_written():
    with pytest.raises(ValueError) as e:
        qex("let stake = edge('shares') / dst(field('shares')) in over('holds', stake) + edge('shares')")
    assert "over('holds', edge('shares') / dst(field('shares')))" in str(e.value) and "combines" in str(e.value)


def make_events():
    """One stock, three insiders. I1 buys on days 2, 3 and 10; I2 buys on day 3; I3 sells on day 4."""
    from qex.relations import Events
    dates = pd.bdate_range("2021-01-04", periods=40)
    close = pd.DataFrame({"X": np.arange(10.0, 50.0), "Y": 5.0}, index=dates)
    ev = [(0, 2, 100.0, 1), (0, 3, 50.0, 1), (0, 10, 10.0, 1), (1, 3, 200.0, 1), (2, 4, 999.0, 0)]
    src_, day, value, buy = map(np.array, zip(*ev))
    rel = Events("trades", ["I1", "I2", "I3"], ["X"], src_, np.zeros(len(ev), int), dates[day].to_numpy(),
                 dict(value=value, buy=buy), start=dates[0], source_name="insider")
    return dict(close=close, relations={"trades": rel}), dates


def test_events_add_up_over_a_window():
    data, dates = make_events()
    with compute_context():
        buyers = qex("over('trades', edge('buy'), how='sources', window=5)").evaluate(data)
        bought = qex("over('trades', edge('value') * edge('buy'), window=5)").evaluate(data)
        day = qex("over('trades', edge('value') * (1 - edge('buy')), window=1)").evaluate(data)
        px = qex("over('trades', dst(close()) * edge('buy'), how='mean', window=3)").evaluate(data)
    x = buyers["X"]
    assert x.iloc[:4].isna().all()                                  # a window of 5 is whole from the fifth day
    assert list(x.iloc[4:9]) == [2, 2, 2, 2, 0]                     # I1 (days 2, 3) and I2 (day 3): each once; gone by day 8
    assert x.iloc[10] == 1 and x.iloc[14] == 1 and x.iloc[15] == 0  # I1 again on day 10, for 5 sessions
    assert bought["X"].iloc[4] == 350 and bought["X"].iloc[7] == 250 and bought["X"].iloc[8] == 0
    assert day["X"].iloc[4] == 999 and day["X"].iloc[5] == 0        # the sale, on its day only
    assert px["X"].iloc[3] == pytest.approx((12 + 13 + 13) / 3)     # the close on each buy's day
    assert (buyers["Y"].iloc[4:] == 0).all()                        # a stock with no events: 0, not missing


def test_events_are_not_snapshots():
    data, _ = make_events()
    for bad, word in [("over('trades', edge('buy'))", "need a window"),
                      ("over('trades', prev(edge('buy')), window=5)", "no snapshots"),
                      ("over('trades', edge('buy'), to='insider', window=5)", "to='stock'")]:
        with pytest.raises(ValueError, match=word):
            qex(bad).evaluate(data)
    snap, _, _ = make()
    with pytest.raises(ValueError, match="relation of snapshots"):
        qex("over('holds', edge('shares'), window=5)").evaluate(snap)


def test_events_before_the_data_are_left_out_and_the_first_window_is_missing():
    data, dates = make_events()
    late = dict(close=data["close"].iloc[3:], relations=data["relations"])      # the data starts after I1's first buy
    with compute_context():
        x = qex("over('trades', edge('value') * edge('buy'), window=5)").evaluate(late)["X"]
    assert x.iloc[:4].isna().all()                                  # the first window is not whole
    assert x.loc[dates[7]] == 250                                   # day 3's buys; day 2's 100 is not piled onto the start
    assert x.loc[dates[10]] == 10


def test_the_look_ahead_check_sees_through_a_relation():
    """An adjusted level stays one on the edges: carried into an alpha or added across a manager's stocks, it is
    refused as it would be without the relation."""
    from qex.adjust import check, LookAhead
    decl = {"close": dict(unit="usd_per_share", adjustment=1), "price": dict(unit="usd_per_share", adjustment=0),
            "shares": dict(unit="shares", adjustment=0)}
    fine = ["over('holds', edge('shares') / dst(field('shares')))",                     # as filed over as traded
            "over('holds', edge('shares') * dst(field('price')))",                       # dollars, as traded
            "over('holds', edge('shares') * dst(close() / delay(close(), 5)))",          # a ratio over time
            "over('holds', edge('value') * dst(field('price')), to='manager')",
            "over('holds', dst(field('price')) > 5, how='count')"]                       # a count is a plain number
    for e in fine:
        assert check(qex(e), decl, mode="warn") == [], e
    with pytest.raises(LookAhead, match="adjusted level"):                              # the alpha is an adjusted level
        check(qex("over('holds', edge('shares') * dst(close()))"), decl)
    with pytest.raises(LookAhead, match="over\\(\\) compares"):                           # across a manager's stocks
        check(qex("over('holds', edge('shares') * src(over(dst(close()), to='manager')))"), decl)
    with pytest.raises(LookAhead, match="rank\\(\\) compares"):                           # across stocks, after over
        check(qex("rank(over('holds', dst(close()), how='mean'))"), decl)


def test_a_relation_from_a_data_layer_s_tables():
    """Two plain tables in, the same relation out: edges outside the snapshots or the stocks are left out, and the
    positions that ended are added with 0."""
    from qex.relations import Relation, Events
    data, dates, known = make()
    r0 = data["relations"]["holds"]
    edges = pd.DataFrame([("A", "2020-03-31", "X", 100, 1000.0), ("A", "2020-03-31", "Y", 50, 1000.0),
                          ("A", "2020-06-30", "X", 100, 1000.0), ("A", "2020-06-30", "Z", 10, 400.0),
                          ("A", "2020-09-30", "X", 60, 600.0), ("A", "2020-09-30", "Z", 10, 400.0),
                          ("B", "2020-03-31", "X", 200, 2000.0), ("B", "2020-09-30", "Y", 300, 6000.0),
                          ("B", "2020-06-30", "X", 999, 1.0),                    # no such snapshot: left out
                          ("A", "2020-03-31", "OTHER", 5, 5.0)],                # not one of the stocks: left out
                         columns=["manager", "report_period", "ticker", "shares", "value"])
    snaps = pd.DataFrame([(m, str(r0.periods[q].date()), pd.Timestamp(known[q, i]))
                          for q in range(3) for i, m in enumerate("AB") if not np.isnat(known[q, i])],
                         columns=["manager", "report_period", "known"])
    r = Relation.from_frames("holds", edges, snaps, source="manager", period="report_period", stocks=["X", "Y", "Z"],
                             source_name="manager")
    assert len(r) == len(r0) and list(r.targets) == ["X", "Y", "Z"]              # with A's two closed positions
    both = dict(data, relations={"holds": r})
    for e in ("over('holds', edge('shares') / dst(field('shares')))", "over('holds', edge('value'), to='manager')",
              "let n = edge('shares') in over('holds', abs(n - prev(n)), to='manager')"):
        with compute_context():
            a = qex(e).evaluate(data)
        with compute_context():
            b = qex(e).evaluate(both)
        assert np.allclose(a.to_numpy(float), b.to_numpy(float), equal_nan=True), e
    ev, _ = make_events()
    t0 = ev["relations"]["trades"]
    table = pd.DataFrame({"owner": t0.sources[t0.source], "ticker": t0.targets[t0.target], "known": pd.to_datetime(t0.known),
                          "value": t0.attrs["value"], "buy": t0.attrs["buy"]})
    t = Events.from_frame("trades", table, source="owner", start=t0.start, source_name="insider")
    with compute_context():
        a = qex("over('trades', edge('value') * edge('buy'), how='sources', window=5)").evaluate(ev)
    with compute_context():
        b = qex("over('trades', edge('value') * edge('buy'), how='sources', window=5)").evaluate(dict(ev, relations={"trades": t}))
    assert a.equals(b)
