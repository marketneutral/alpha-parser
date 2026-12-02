# Relations

Every other operator gives a number per date and stock. Some facts are not about a stock: a 13F says what a
**manager** holds, a Form 4 what an **insider** traded, an estimate what an **analyst** expects. A **relation**
brings such facts into qex as a table of dated edges, and five functions move numbers between the stocks, the
sources and the edges.

An expression that uses none of the five is unaffected in every way: its values, its cache key and its charge are
what they were.

## The model in four lines

1. **One table shape.** A relation is a named table of edges: `source`, `target`, `asof`, `known`, `until`, `prev`,
   plus numeric attributes. An edge **counts** on date d when `known <= d < until`.
2. **Two kinds of value.** A *node value* is one number per node per date; a node is a stock or one of the
   relation's sources. An *edge value* is one number per edge.
3. **Five functions.** `edge`, `dst`, `src`, `prev`, `over`.
4. **An alpha is a node value on stocks.** A relation expression becomes one when it ends in `over(...)` to stocks.

## What a relation is

A relation is a dataset in the data, beside the fields: `data['relations'][name]`. The name is what an expression
writes first: `over('holds', ...)` reads the relation named `holds`. A data layer provides the relations and their
names; qexarena's panel provides `'holds'` (13F holdings) and `'trades'` (insiders' trades).

| Column | Meaning |
|---|---|
| `source` | Who the edge comes from: a manager, an insider, an analyst, or a stock |
| `target` | The stock the edge points at |
| `asof` | The date the edge's facts describe: the quarter end of a 13F. Where there is no such date, `known` |
| `known` | The first session on which the edge can be used |
| `until` | The first date on which the edge no longer counts. Empty: never |
| `prev` | The edge this one replaced; or `zero`: it replaced nothing and the previous value is 0; or empty: there is no previous value |
| attributes | Numeric columns, read with `edge(relation, attribute)` |

A relation also says what its ends are called: `'holds'` calls its sources `manager` and its targets `stock`, so
`to='manager'` and `to='stock'` work on it. And it names the set its sources belong to. Where that set is `stock`
(a supplier-to-customer relation, say), a value about its sources is an ordinary stock value.

**When an edge counts.** On date d, with the optional `window=n` of `over`:

```
known <= d   and   (until is empty or d < until)   and   (no window, or d is one of the n sessions from known)
```

Nothing that became known after d is used on d, so no expression can look ahead.

**How the two relations of qexarena fill the columns**

| Relation | `asof` | `until` | `prev` |
|---|---|---|---|
| `'holds'` (13F) | quarter end | the day the same manager's next 13F becomes known, or 201 days after the quarter end, whichever is first | the same manager's edge to the same stock for the quarter before; `zero` if it filed for that quarter without the stock; empty if it did not file |
| `'trades'` (Form 4) | `known` | empty: a trade is never replaced | empty |

`'holds'` has one more kind of row. Where a manager held a stock in one 13F and not in the next, the next 13F gets
a **closing edge** to that stock with every attribute 0. Without it an exit could not be seen.

## The two kinds of value

| Kind | One number per | Stored as |
|---|---|---|
| node value | node per date | a table: dates down, nodes across |
| edge value | edge | one column: a row per edge |

A node value belongs to a set of nodes: `stock`, or a relation's sources (`manager`, `insider`). Every node value
covers every date of the data and is missing where it has no number.

What the operators you already know do on each:

| Operators | Node value on stocks | Node value on another set | Edge value |
|---|---|---|---|
| arithmetic, comparisons, `where`, `abs`, `log`, `min`, `max` | number by number | number by number | number by number |
| time series: `ts_mean`, `delay`, ... | along dates | along dates, in sessions; to step by filings use `prev` | refused: use `prev` |
| cross-section: `rank`, `zscore`, ... | across stocks | across the nodes with a number that date | refused: add up first |
| all others: `group_demean`, `regression_neut`, ... | as always | refused | refused |

Two rules cover it. Both sides of an operation are the same kind, on the same set or the same relation (or one is
a constant). And to combine two kinds, convert one: `dst` takes a stock value to an edge value, `src` takes a
source's value to an edge value, `over` takes an edge value to a node value.

## The functions

`relation` is the first argument of each. It may be left out wherever the expression names the relation in another
function; an expression that uses two relations names it in every function.

The examples run on a toy: four stocks X, Y, Z, W, each worth 10,000, and three managers who each file three 13Fs.
ALPHA sells all its X between March and June. A printed table shows the dates on which a number changes.

### edge

<p class="sig"><code>edge(relation, attribute)</code></p>

An attribute of each edge. It is where every relation expression starts.

| Argument | Values |
|---|---|
| `relation` | the name of a relation in the data: `'holds'` |
| `attribute` | one of the relation's attributes. `'holds'`: `'shares'`, `'value'`. `'trades'`: `'value'`, `'buy'`, `'sell'`, `'ceo_cfo'`, `'officer'`, `'director'`, `'tenpct'` |

**Returns** an edge value.

```qex
edge('holds', 'shares')
```

### dst

<p class="sig"><code>dst(relation, x, at='edge')</code></p>

A stock's number on each edge that points at the stock. (`dst`: destination.)

| Argument | Values |
|---|---|
| `x` | an expression that gives a stock value |
| `at` | `'edge'` (the default): read `x` on the last session on or before the edge's `asof`. `'now'`: read `x` on the date being evaluated |

**Returns** an edge value. Missing where the target is not a stock of the data, and with `at='edge'` where `asof`
is before the data begins. `x` is computed over every stock: a universe is not applied inside `dst`.

```qex
edge('holds', 'shares') / dst(field('shares'))      # each holding as a fraction of the company, at the quarter end
```

### src

<p class="sig"><code>src(relation, m, at='edge')</code></p>

A source's number on each edge that comes from the source. (`src`: source.)

| Argument | Values |
|---|---|
| `m` | an expression that gives a value about the relation's sources |
| `at` | `'edge'` (the default): read `m` on the session the edge became `known`. `'now'`: read `m` on the date being evaluated |

**Returns** an edge value. With `at='edge'`, missing where `known` is before the data begins.

The two defaults read on different dates on purpose. A stock's number describes the stock on the date the edge's
facts describe, so `dst` reads on `asof`. A source's number is built from its own edges, and this edge does not
count before `known`, so `src` reads on `known`.

```qex
let val = edge('holds', 'value') in val / src(over(val, to='manager'))      # a holding's weight in its manager's book
```

### prev

<p class="sig"><code>prev(relation, v, n=1)</code></p>

`n` filings back. `n` is a whole number, 1 or more; `prev(v, 2)` equals `prev(prev(v))`.

**On an edge value:** the same thing on the edge this one replaced. Where `prev` is `zero` the result is 0; where
it is empty the result is missing.

```qex
let n = edge('shares') in over('holds', (n > 0) & (prev(n) == 0))      # managers that started holding each stock
```

**On a source's number:** the number as it stood on the last session before the source's `n`-th latest update. A
source's updates are the dates one of its edges starts to count: for a manager, its filing days. Missing while the
source has fewer than `n` updates.

```qex
prev('holds', over(edge('value'), to='manager'))        # each manager's book in its previous 13F
```

```
date        ALPHA  BETA  INDEX
2020-01-01    NaN   NaN    NaN
2020-07-20    NaN   NaN   3000
2020-08-03    NaN  1500   3000
2020-08-17   2000  1500   3000
2020-11-16   4000  1500   3000
```

Time-series operators on a manager's number count **sessions**: `delay(m, 1)` is yesterday's number. To step by
filings use `prev`: a mean over the last four filings is `(m + prev(m) + prev(m, 2) + prev(m, 3)) / 4`.

For a manager's number more than one filing back, step the manager's number
(`prev(over(e, to='manager'), 2)`), not its edges: `over(prev(e, 2), to='manager')` only reaches stocks that still
have an edge in the current 13F.

### over

<p class="sig"><code>over(relation, e, to='target', how='sum', where=None, window=None)</code></p>

Adds up the edges that count on each date. `e` is an edge value, or a constant, which is that number on every edge.

| Argument | Values |
|---|---|
| `to` | `'target'` (the default) or `'source'`; also the relation's own words, so `to='stock'` and `to='manager'` on `'holds'` |
| `how` | `'sum'` (the default), `'count'`, `'mean'`, `'min'`, `'max'`, `'median'`, `'std'`, `'sources'`, `'targets'` |
| `where` | an edge value used as a condition: only edges on which it is not 0 and not missing take part |
| `window` | a whole number of sessions, 1 or more: only edges that became known in the last `window` sessions |

**Returns** a node value: on stocks with `to='target'`, on the relation's sources with `to='source'`.

**Which edges take part** at (date, node): the edge counts that date; its target (or, with `to='source'`, its
source) is the node; `where` is not given or holds on it; and `e` is not missing on it. A zero is a number.

| `how` | Over the edges that take part |
|---|---|
| `sum` | the sum of `e` |
| `count` | the number of edges on which `e` is not 0 |
| `mean` | the sum divided by the number of edges that take part |
| `min`, `max`, `median` | the smallest, the largest and the middle number |
| `std` | the sample standard deviation; missing with fewer than two edges |
| `sources` | the number of distinct sources among the edges on which `e` is not 0 (`to='target'` only) |
| `targets` | the number of distinct targets among the edges on which `e` is not 0 (`to='source'` only) |

**A node with no edge taking part**

| | Result |
|---|---|
| to targets, before the relation's first `known` date | missing for every stock |
| to targets, after it (a stock that is never a target included) | `sum`, `count`, `sources`: 0. The others: missing |
| to sources, a source none of whose edges counts that date | missing |
| to sources, otherwise | `count`, `targets`: 0. Everything else, `sum` included: missing |

```qex
over('holds', edge('shares') / dst(field('shares')))        # institutional ownership
```

```
date           X    Y     Z    W
2020-01-01   NaN  NaN   NaN  NaN
2020-04-20   0.1  0.1   0.1    0
2020-05-04  0.15  0.1   0.2    0
2020-05-18  0.25  0.2   0.2    0
2020-08-17  0.15  0.3   0.4    0
2020-11-02  0.16  0.3   0.4    0
2020-11-16  0.16  0.3  0.25    0
```

```qex
over(edge('holds', 'value'), to='manager')                  # each manager's book, by date
rank(over(edge('holds', 'value'), to='manager'))            # and its rank among the managers known that date
```

**Count a condition.** A closing edge is an edge, so a bare 1 counts a manager that sold out:

```qex
over('holds', edge('shares') > 0, how='count')              # holders
over('holds', edge('shares'), how='mean', where=edge('shares') > 0)      # mean shares among holders
```

**`at='now'` crosses the relation.** It is how a stock's number today is added up into its holders, and a holder's
number today into its stocks:

```qex
let val = edge('holds', 'value'), w = val / src(over(val, to='manager')) in over(w * dst(returns(1), at='now'), to='manager')
```

That is the return today of each manager's book. On one side `at='now'` is redundant:
`over(e * dst(x, at='now'))` equals `over(e) * x`. One more use: to divide an edge by a total over its target, read
the total with `at='now'`, as in `s / dst(over(s), at='now')`.

**`window` on any relation.** On `'trades'`, whose edges never end, a relation expression nearly always has one:

```qex
over('trades', edge('buy'), how='sources', window=126)                                       # distinct buyers
over('trades', edge('value') * (edge('buy') - edge('sell')), window=63) / field('mcap')      # net buying over market cap
over('trades', edge('value'), how='mean', where=edge('buy'), window=126)                     # the mean size of a buy
over('trades', edge('buy'), to='insider', window=126)                                        # each insider's buys
```

Without `window`, `over` on `'trades'` adds up every trade since the data began.

## Recipes

13F holdings, a number per stock:

```qex
let s = edge('shares') / dst(field('shares')) in over('holds', s - prev(s))                       # change in ownership
let s = edge('shares') / dst(field('shares')) in over('holds', s ** 2) / over('holds', s) ** 2    # concentration of ownership
over('holds', edge('shares') / dst(field('shares')), how='max')                                   # the largest holder's stake
let s = edge('shares') / dst(field('shares')) in over('holds', s, where=s >= 0.05)                # ownership by holders of 5% or more
let val = edge('value') in over('holds', val / src(over(val, to='manager')), how='mean', where=edge('shares') > 0)      # conviction
let val = edge('value'), big = rank(over(val, to='manager')) > 0.9 in over('holds', edge('shares') / dst(field('shares')) * src(big))
```

13F holdings, a number per manager:

```qex
over('holds', edge('shares') > 0, to='manager')                                                   # number of positions
let val = edge('holds', 'value'), w = val / src(over(val, to='manager')) in over(w ** 2, to='manager')      # concentration of the book
over('holds', edge('value') / dst(close()) * dst(close(), at='now'), to='manager')                # the book at today's prices
```

Turnover since the previous 13F, and the fraction of each company held by the slowest third of managers:

```qex
let stake = edge('shares') / dst(field('shares')),
    book = over(edge('value'), to='manager'),
    turn = over(abs(stake - prev(stake)) * dst(field('mcap')), to='manager') / ((book + prev(book)) / 2)
in over('holds', stake * src(rank(turn) <= 1 / 3))
```

Two links, out to the managers and back: the return today of the books that hold each stock.

```qex
let val = edge('value'), w = val / src(over(val, to='manager')), s = edge('shares') / dst(field('shares')),
    b = over(w * dst(returns(1), at='now'), to='manager')
in over('holds', s * src(b, at='now'))
```

Insiders, with the role as an attribute of the trade:

```qex
over('trades', edge('value'), where=edge('buy') * edge('ceo_cfo'), window=126)                    # dollars bought by the CEO or CFO
over('trades', edge('buy') * (src(over(edge('buy'), to='insider', window=504)) == 1), window=21)  # first buy in 504 sessions
```

The same five functions cover relations a data layer may add: analyst estimates, ideas, customers, peers. With a
relation `'estimates'` whose edges are replaced one analyst and stock at a time:

```qex
over('estimates', edge('eps'), how='mean')                                                        # consensus
over('estimates', edge('eps'), how='std') / abs(over('estimates', edge('eps'), how='mean'))       # dispersion
let e = edge('estimates', 'eps') in over(e > prev(e), window=21) - over(e < prev(e), window=21)   # revisions up less down
```

And with a relation `'customers'` from each supplier to the customers it names, both ends stocks:

```qex
over('customers', edge('rev_share') * dst(returns(1), at='now'), to='supplier')                   # customer momentum
```

## What is refused, and what the message says

Kinds are worked out when the expression is parsed, before any data is read. Each message names the part and says
what to write.

| Refused | Example |
|---|---|
| An edge value combined with a node value | `edge('holds', 'shares') + close()` |
| A time-series or cross-section operator on an edge value | `over('holds', rank(edge('shares')))` |
| `over` given a node value | `over('holds', close())` |
| A stock value combined with a value about another set | `over('holds', edge('shares')) + over(edge('value'), to='manager')` |
| A group or regression operator on a value about sources | `group_demean(over(edge('holds', 'value'), to='manager'), 'sector')` |
| No relation named anywhere | `edge('shares') * 2` |
| A relation or an attribute that does not exist | `over('owners', edge('shares'))`, `over('holds', edge('price'))` |
| A `to`, `how`, `at`, `window` or `prev` count that is not allowed | `over('holds', edge('shares'), to='fund')` |
| `how='sources'` with `to='source'`, and `how='targets'` with `to='target'` | `over('holds', edge('shares'), how='targets')` |
| A `where` that is not an edge value of the relation | `over('holds', edge('shares'), where=close())` |
| Edge values of two relations combined | `edge('holds', 'shares') * edge('trades', 'buy')` |
| `known(...)`, 0.25's function | delete `known( )` and keep what is inside |

## The charge

One operator for each function call. The arguments `at`, `how`, `window` and the `prev` count are not operators. An
expression given to `where=` is charged like any other.

## Coming from 0.25

| 0.25 | Now |
|---|---|
| `known(relation, m)` | `m` |
| `rank(known(m))` | `rank(m)` |
| `delay(m, k)` on a manager's per-quarter value | `prev(m, k)` |
| `ts_mean(m, 4)` on a manager's per-quarter value | `(m + prev(m) + prev(m, 2) + prev(m, 3)) / 4` |
| `over(e, how='mean')` where zeros were meant to be left out | `over(e, how='mean', where=c)` with the condition written, such as `edge('shares') > 0` |
| `over(e, to='manager')` read as a table by quarter | it is a table by date |

Three of these change numbers without an error: `how='mean'` now counts a zero as a number; a time-series operator
on a manager's number now counts sessions; and a manager's table has a row per date. Everything else that made no
per-quarter value is as it was.

## What it does not do

| Not covered | Where it goes |
|---|---|
| The top k edges of a node | `how='max'` gives the top one; a threshold in `where=` gives a top group; an exact top k is an attribute from the data layer |
| A stock-by-stock table derived from a relation | Build it outside and load it as a stock-to-stock relation. A sum through shared sources needs no such table (two `over` steps) |
| Chains of any length, and cycles | Each `over` is one link |
| A mean over many filings | `prev` terms written out |

[The design, and how it was checked →](../../design/relations.md)
