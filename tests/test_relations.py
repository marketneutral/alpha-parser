"""Relations (relations.py, domains.py): what the spec's examples (test_relations_spec.py) do not cover: the look-ahead
check through a relation, the loaders' filters, the universe, the cache, and 0.25's names that still work."""
import numpy as np
import pandas as pd
import pytest

from qex import qex, compute_context
from qex.relations import Relation, Events
from qex.domains import domain, STOCK, DAILY, EDGE

import os, sys
sys.path.insert(0, os.path.dirname(__file__))
from test_relations_spec import DATA, DATES, STOCKS, SPEC  # noqa: E402


def test_what_an_expression_is_about():
    assert domain(qex("rank(-returns(5))")) == (STOCK, None)
    assert domain(qex("over('holds', edge('shares'))")) == (STOCK, None)
    assert domain(qex("rank(over(edge('holds', 'value'), to='manager'))")) == (DAILY, "manager")
    assert domain(qex("edge('holds', 'shares') * 2")) == (EDGE, "holds")
    assert domain(qex("over('customers', edge('rev_share'), to='supplier')")) == (STOCK, None)   # its sources are stocks
    assert domain(qex("over('errors', edge('errors', 'abs_err'), to='analyst')")) == (DAILY, "analyst")


def test_a_refusal_reads_as_the_expression_was_written():
    with pytest.raises(ValueError) as e:
        qex("let stake = edge('shares') / dst(field('shares')) in over('holds', stake) + edge('shares')")
    assert "over('holds', edge('shares') / dst(field('shares')))" in str(e.value) and "combines" in str(e.value)


def test_the_look_ahead_check_sees_through_a_relation():
    """An adjusted level stays one on the edges: carried into an alpha or added across a manager's stocks, it is
    refused as it would be without the relation."""
    from qex.adjust import check, LookAhead
    decl = {"close": dict(unit="usd_per_share", adjustment=1), "price": dict(unit="usd_per_share", adjustment=0),
            "shares": dict(unit="shares", adjustment=0)}
    fine = ["over('holds', edge('shares') / dst(field('shares')))",                     # as filed over as traded
            "over('holds', edge('shares') * dst(field('price')))",                       # dollars, as traded
            "over('holds', edge('shares') * dst(close() / delay(close(), 5)))",          # a ratio over time
            "over('holds', edge('value') / dst(close()) * dst(close(), at='now'), to='manager')",    # carried by a price ratio
            "over('holds', edge('value') * dst(field('price')), to='manager')",
            "over('holds', edge('shares'), where=dst(field('price'), at='now') > 5)",
            "over('holds', dst(field('price')) > 5, how='count')"]                       # a count is a plain number
    for e in fine:
        assert check(qex(e), decl, mode="warn") == [], e
    with pytest.raises(LookAhead, match="adjusted level"):                              # the alpha is an adjusted level
        check(qex("over('holds', edge('shares') * dst(close()))"), decl)
    with pytest.raises(LookAhead, match="over\\(\\) compares"):                           # across a manager's stocks
        check(qex("over('holds', edge('shares') * src(over(dst(close()), to='manager')))"), decl)
    with pytest.raises(LookAhead, match="rank\\(\\) compares"):                           # across stocks, after over
        check(qex("rank(over('holds', dst(close()), how='mean'))"), decl)


def test_a_loader_leaves_out_what_is_not_in_the_filings_or_the_stocks():
    h = pd.DataFrame([("A", "2020-03-31", "X", 100.0), ("A", "2020-03-31", "OTHER", 5.0), ("B", "2020-03-31", "X", 999.0)],
                     columns=["manager", "quarter", "ticker", "shares"])
    f = pd.DataFrame([("A", "2020-03-31", "2020-05-18")], columns=["manager", "quarter", "known"])
    r = Relation.from_frames("small", h, f, source="manager", period="quarter", stocks=STOCKS, source_name="manager")
    assert len(r) == 1 and list(r.targets) == ["X"] and list(r.sources) == ["A"]
    assert r.dtype == np.float32                                   # a data layer's relation is stored in 32 bits
    ev = pd.DataFrame(dict(owner=["I", "I"], ticker=["X", "OTHER"], known=["2020-02-03", "2020-02-03"], buy=[1.0, 1.0]))
    assert len(Events.from_frame("ev", ev, source="owner", stocks=STOCKS, source_name="insider")) == 1


def test_sums_are_in_64_bits_whatever_the_edges_are_stored_in():
    big = pd.DataFrame(dict(source=["A", "B", "C"], ticker=["X", "X", "X"], known=["2020-02-03", "2020-02-04", "2020-02-05"],
                            v=[1e9, 1.0, -1e9]))
    data = dict(DATA, relations={"big": Relation.from_events("big", big)})
    out = qex("over('big', edge('v'))").evaluate(data)
    assert out.loc["2020-02-05", "X"] == 1.0                        # the 1 survives the billion coming and going
    assert qex("over('big', edge('v'), window=1)").evaluate(data).loc["2020-02-06", "X"] == 0.0


def test_the_universe_is_not_applied_inside_a_relation_function():
    from qex.universe import cross_section_universe
    member = pd.DataFrame(True, index=DATES, columns=STOCKS)
    member["Z"] = False
    e = "over('holds', edge('shares') * dst(rank(field('shares'))))"
    plain = qex(e).evaluate(DATA)
    with cross_section_universe(member):
        inside = qex(e).evaluate(DATA)
    assert np.allclose(plain.to_numpy(), inside.to_numpy(), equal_nan=True)


def test_a_part_used_twice_is_computed_once():
    with compute_context() as ctx:
        qex("let s = edge('shares') / dst(field('shares')) in over('holds', s) + over('holds', s ** 2)").evaluate(DATA)
        keys = [k for k in ctx.cache if isinstance(k, tuple) and k and k[0] == "Div"]
        assert len(keys) == 1
        n = len(ctx.cache)
        qex("over('holds', edge('shares') * dst(field('ret'), at='now'), to='manager')").evaluate(DATA)
        assert not any(isinstance(k, tuple) and k and k[0] == "Mul" for k in list(ctx.cache)[n:])     # a dated value is not cached


def test_0_25s_names_still_build_the_same_table():
    r = Events("trades2", ["I1", "I2"], ["X"], np.array([0, 1]), np.array([0, 0]),
               pd.to_datetime(["2020-02-05", "2020-02-03"]).to_numpy(), dict(buy=np.array([1.0, 1.0])), source_name="insider")
    assert isinstance(r, Relation) and list(r.table()["known"]) == ["2020-02-03", "2020-02-05"]
    data = dict(DATA, relations={"trades2": r})
    out = qex("over('trades2', edge('buy'), how='sources', window=21)").evaluate(data)
    assert out.loc["2020-02-05", "X"] == 2 and out.loc["2020-03-09", "X"] == 0
    for word in ("stock", "target"):                                # 0.25's to='stock' is the default still
        assert qex(f"over('holds', edge('shares'), to='{word}')").evaluate(DATA).equals(qex("over('holds', edge('shares'))").evaluate(DATA))
