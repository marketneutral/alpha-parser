# Relations: entities and the edges between them

*A design and a working prototype (branch `relations`: `src/qex/relations.py`, `src/qex/domains.py`,
`tests/test_relations.py`). Not released; no existing expression changes.*

## Why

Some facts are not about a stock. A 13F says what a **manager** holds; a Form 4 says what an **insider** traded.
Until now the data layer turned them into per-stock fields (`inst_ownership`, `inst_transient_share`,
`insider_buyers_21d`, a crowding score), and every such field fixed research choices where the search cannot reach
them: a threshold, a window, a weighting. The rule we want is the opposite: **the data layer carries facts and when
they were known; every choice is written in qex.** That needs qex to see the managers.

## The model

- **Entities.** Stocks, and the sources of a relation (managers, insiders, later funds).
- **A relation** is a set of dated edges from a source to a stock, in **snapshots**: a source's whole set of edges for
  a period (a manager's 13F for a quarter). Each edge has attributes (`shares`, `value`).
- **Known.** The data gives each snapshot the session from which it counts (a 13F: the session after it was filed).
  A snapshot is **current** from then while it is its source's latest period known and its period ended at most the
  relation's `stale_days` before (200 for 13F).
- **A snapshot's edges include the ones that ended**: a stock the source held in its previous snapshot and not in
  this one is an edge with attributes 0, so a change sees an exit.

The data layer's whole job for a relation: identity (which filer, which stock), cleaning, and the known dates.
Nothing aggregated.

## What an expression can be about

| it is about | one value per | written |
|---|---|---|
| stocks | date and stock | every expression until now |
| a source's snapshots | snapshot (manager and quarter) | `over(rel, e, to='source')` |
| sources, day by day | date and source | `known(rel, m)` |
| edges | edge of a snapshot (one holding in one 13F) | `edge`, `dst`, `src`, `prev` |

## The operators

| operator | gives | meaning |
|---|---|---|
| `edge('shares')` | edges | an attribute of each edge |
| `dst(x)` | edges | a stock expression on the edges: its value at the end of each snapshot's period |
| `src(m)` | edges | a source expression on its edges |
| `prev(e)` | edges | the same edge in the source's previous snapshot: 0 if it had one without the edge, missing if it had none |
| `over(e, to='manager')` | snapshots | each snapshot's edges added up |
| `over(e)` | stocks | the edges into each stock added up, each day, over each source's current snapshot |
| `known(m)` | sources, daily | each source's current snapshot's value, day by day |

`over` takes `how='sum'` (default), `'count'` (edges with a value that is not 0 or missing) or `'mean'`; `to=` is
`'stock'` (default), `'source'`, or the relation's own word for its sources (`'manager'` for `holds`).

**The relation is named once.** Every operator takes the relation's name first (`over('holds', e)`,
`edge('holds', 'shares')`); one written without it belongs to the relation the expression names elsewhere, usually in
the last `over`. An expression that names two relations must name each operator's; one that names none is refused.

Every existing operator is unchanged and works wherever it has a meaning: arithmetic, comparisons, `where`, the math
functions edge by edge or snapshot by snapshot; time-series operators along a source's snapshots
(`ts_mean(x, 4)`: its last four quarters) or along days; cross-sectional operators across the sources of a day.

## Point in time

- `over(..., to='stock')` and `known()` use current snapshots only: a day's value uses nothing filed after it.
- A snapshot's own values (its edges, its totals, its change from the previous one) are known when it is.
- **A comparison across sources is not.** On the day one 13F is filed, most others for the quarter are not in. So a
  cross-sectional operator is refused on per-snapshot values and allowed on `known(...)`, where `rank` ranks among the
  sources current that day; `src` of a daily value takes it on the day the snapshot became known and holds it for the
  snapshot's life. (This is the rule data-manager's 13F labels already follow.)

## Checked when parsed

`domains.py` gives every expression a domain and refuses what does not fit, naming the part and what to write:
combining parts about different things, a time-series operator on edges (`prev` is an edge's past), a
cross-sectional operator on snapshots (wrap in `known`) or on edges (add them up first), any other operator off
stocks. An expression with no relation operator is not checked at all.

## Examples (13F: `holds`, managers to stocks)

```
ownership = over('holds', edge('shares') / dst(field('shares')))
holders   = over('holds', edge('shares') / dst(field('shares')) > 0, how='count')
```

Fast money, the crowding score, whole:

```
let stake  = edge('shares') / dst(field('shares')),          # each holding as a share of the company
    val    = edge('value'),
    book   = over(val, to='manager'),                        # a manager's book, per 13F
    w      = val / src(book),                                # a holding's weight in its book
    hhi    = over(w ** 2, to='manager'),                     # the manager's concentration
    traded = over(abs(stake - prev(stake)) * dst(field('mcap')), to='manager'),
    turn   = ts_mean(traded / ((book + delay(book, 1)) / 2), 4),      # its turnover, last 4 quarters
    cw     = field('mcap') / sqrt(group_sum(field('mcap') ** 2, 'all')),
    sim    = over(w * dst(cw), to='manager') / sqrt(hhi),    # its similarity to the market
    pt = rank(known(turn)), ph = rank(known(hhi)), ps = rank(known(sim)),
    indexer = ((pt <= 1 / 3) & (ph <= 1 / 3)) | (ps >= 0.8),
    weight  = where(indexer, 0, pt ** 3 * ph)
in over('holds', min(stake, 0.05) * src(weight))
```

The cap (0.05), the powers, who counts as index-like and the reference group are all written, so an alpha can change
any of them. `complexity()` charges it 56 operators.

## What the prototype shows (panel df0d2f85, 13F 2013-06 to 2021-12)

35 million edges, 9,384 managers, 8,822 stocks, 35 quarters; loaded in 28 seconds.

| expression | against | result |
|---|---|---|
| ownership | the panel's `inst_ownership`, 4 days, every stock | equal on all 8,822 |
| holders | `inst_holders` | equal on all 8,822 |
| holder HHI | `inst_hhi` | equal on 97% to 100%; the rest are single-holder dust (ownership under 1e-7), a rounding limit |
| a manager's book, HHI, index similarity | `institution_profiles` | equal (book, HHI 100%; similarity 99.9%) |
| a manager's turnover | `turnover_4q` | rank correlation 0.99: the expression uses the change in stake, the panel split-adjusted shares |
| fast money, one expression | the crowding study's exact score, 5 days, US 3000 | rank correlation 0.96 to 0.99 |

Each `over(..., to='stock')` takes under 2 seconds for the whole history; fast money, 13 seconds.

The fast-money differences are the design's, not errors: managers are ranked among those current each day (the
study ranks among a quarter's filers, including those not yet filed), stakes are over shares at the quarter's end
(the study: on the formation day), and a manager whose new 13F is not in yet still counts with its last one.

## Events (insider trades)

A relation of events (`Events`) has no snapshots: each edge is one dated event. `over(e, window=n)` adds the events
known in the last n sessions; `how='sources'` counts the distinct sources among them; `dst(x)` is the stock's value
on the event's session. The panel's insiders.parquet is already this relation (2.3 million trades, 104,685 insiders).

| expression | against | result |
|---|---|---|
| `over('trades', edge('buy') * (edge('ceo_cfo') + edge('officer') + edge('director')), how='sources', window=21)` | `insider_buyers_21d`, 2015 to 2021 | equal on 8.0 million stock-days |
| the same with `sell`, window 126 | `insider_sellers_126d` | equal on 7.5 million |
| `edge('buy') * edge('ceo_cfo')`, window 63 | `insider_ceo_cfo_buyers_63d` | equal on 7.8 million |
| `edge('sell') * edge('tenpct')`, window 10 | `insider_10pct_sellers_10d` | equal on 8.0 million |
| `edge('value') * edge('buy') * ...`, window 1 | `insider_buy_value` | equal on 8.1 million (to 32-bit rounding) |

About a second each. The panel's 60 windowed insider fields are one pattern with three parameters.

## Limits of the prototype

- Edge values are 32-bit; a sum over stocks is good to about 1e-15 of what has passed through it, so the ratio of two
  sums is unreliable where ownership is dust.
- `over` has sum, count and mean; no max, no "largest ten" (`inst_top10_share` needs a rank within a stock's edges).
- Two relation shapes: snapshots and events. Events add up to stocks only (not to an insider), and a role is an
  attribute of the trade, as the Form 4 states it, not an interval of its own.
- An edge's split-adjusted shares are not in the relation yet, so turnover is from stakes.

## Rules for adoption

1. No existing operator changes meaning; expressions without relations parse, evaluate and are charged as before.
   The test: every sealed qexarena alpha and every alpha_lab result gives identical values and operator counts.
2. No panel field is removed while a sealed alpha reads it.
3. Only stock expressions can be an alpha; every other domain is an intermediate step.
