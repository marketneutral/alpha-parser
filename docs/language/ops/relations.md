# Relations

Every other operator gives a value per date and stock. Some facts are not about a stock: a 13F says what a
**manager** holds, a Form 4 what an **insider** traded. A **relation** brings them into qex as dated edges from a
source (a manager, an insider) to a stock, and these operators move between the three things an expression can then
be about: stocks, a relation's sources, and its edges.

!!! note "Experimental"
    Relations are in the language for research on data that provides them
    (`data['relations']['holds']`); the operators and their names may still change. An expression that uses none of
    them is unaffected in every way: its values, its cache key and its complexity are what they were.

## In one picture

```
            src(m)                       dst(x)
 managers ──────────►   holdings   ◄────────── stocks
 (a 13F per quarter)   (the edges)             (every day)
     ▲                    │    │                  ▲
     └── over(e, to='manager')  └──── over(e) ─────┘
```

A value starts on one side, is carried onto the edges (`src` from the manager, `dst` from the stock, `edge` for what
the edge itself says), is combined there with ordinary arithmetic, and is added up to the other side with `over`.

## Two shapes of relation

**Snapshots** (`holds`: a manager's 13F for a quarter). A source's whole set of edges for a period, known from a
session the data gives (a 13F: the session after it was filed). A snapshot is **current** from then while it is the
source's latest period known and the period ended at most the relation's staleness limit before (200 days for 13F).
A snapshot's edges include the ones that ended: a stock held in the previous snapshot and not in this one is an edge
with attributes 0, so a change sees an exit.

**Events** (`trades`: an insider's transactions). Each edge is one dated event, known from its own session. There
are no snapshots: an event counts in a window of sessions after it is known.

## What an expression is about

| It is about | One value per | Written with |
|---|---|---|
| stocks | date and stock | every other operator; `over(e)` |
| a source's snapshots | snapshot (a manager and a quarter) | `over(e, to='manager')` |
| sources, day by day | date and source | `known(m)` |
| edges | edge (one holding in one 13F; one trade) | `edge`, `dst`, `src`, `prev` |

The parts of an expression must be about the same thing, and qex checks that when it parses: it refuses, naming the
part, an edge value added to a stock value, a time-series operator on edges, a cross-sectional operator on
snapshots or edges, and any other operator off stocks.

## Naming the relation

Every relation operator takes the relation's name first: `over('holds', e)`, `edge('holds', 'shares')`. **Once in an
expression is enough**: an operator written without it belongs to the relation the expression names elsewhere,
usually in the last `over`.

```qex
over('holds', edge('shares') / dst(field('shares')))
let stake = edge('shares') / dst(field('shares')) in over('holds', min(stake, 0.05))
```

An expression that names two relations must name each operator's; one that names none is refused.

### edge

<p class="sig"><code>edge(attribute)</code></p>

An attribute of each edge. The data says which a relation has:

| Relation | Attributes |
|---|---|
| `holds` (13F) | `'shares'`, `'value'` (dollars), as the 13F reports them |
| `trades` (Form 4) | `'value'` (dollars), `'buy'` and `'sell'` (1 or 0), and the insider's role on the filing, 1 or 0: `'ceo_cfo'`, `'officer'`, `'director'`, `'tenpct'` |

An edge value is not a result by itself: carry it to stocks or to sources with `over`.

```qex
over('holds', edge('value'))                                  # the dollars 13F filers hold in each stock
over('trades', edge('value') * edge('buy'), window=21)        # the dollars insiders bought in the last 21 sessions
```

### dst

<p class="sig"><code>dst(x)</code></p>

A stock expression carried onto the edges that point at the stock. For a snapshot it is the value at the end of the
snapshot's period (`dst(field('shares'))`: shares outstanding at the quarter's end); for an event, the value on the
event's session.

```qex
over('holds', edge('shares') / dst(field('shares')))          # each holding as a fraction of the company, added up
over('holds', edge('value') * dst(volatility(63)), to='manager') / over('holds', edge('value'), to='manager')
```

The second line is a manager's own number: the dollar-weighted volatility of what it holds.

### src

<p class="sig"><code>src(m)</code></p>

A source expression carried onto the source's edges. A per-snapshot value goes to that snapshot's edges. A daily
value (`known(...)`, or anything built on it) is taken **on the day the snapshot became known** and kept for the
snapshot's life.

```qex
let book = over(edge('value'), to='manager') in over('holds', edge('value') / src(book), how='mean')
let book = over(edge('value'), to='manager') in over('holds', edge('shares') * src(rank(known(book)) > 0.9))
```

The first is the average weight a stock has in its holders' books. The second is the shares held by the largest
tenth of managers, ranked by the size of their books among the managers current each day.

### prev

<p class="sig"><code>prev(e)</code></p>

The same edge in the source's previous snapshot: 0 if the source had one and the edge was not in it (a new
position), missing if the source had no previous snapshot. Snapshot relations only.

```qex
let n = edge('shares') in over('holds', abs(n - prev(n)) * dst(close()), to='manager')
let n = edge('shares') in over('holds', (n > 0) & (prev(n) == 0), how='count')
let n = edge('shares') in over('holds', (n == 0) & (prev(n) > 0), how='count')
```

A manager's dollars traded over the quarter; the managers that started holding each stock in their latest 13F; the
managers that sold out of it. A stake over shares outstanding (`edge('shares') / dst(field('shares'))`) is unchanged
by a split between the two quarters, where a raw share count is not.

### over

<p class="sig"><code>over(e, to='stock', how='sum')</code></p>

A relation's edges added up.

- `to='stock'` (the default): the edges into each stock, **each day, over each source's current snapshot**. A day's
  value uses nothing known after it. A stock with no edge that day gets 0; days before the relation's first snapshot
  is known are missing.
- `to='source'`, or the relation's own word for its sources (`'manager'`): each snapshot's edges, one value per
  snapshot; missing where the source has no snapshot.
- For an event relation, `window=n` adds the events known in the last `n` sessions, and `how='sources'` counts the
  distinct sources among them.

`how` is `'sum'`, `'count'` (edges whose value is not 0 or missing), `'mean'`, or for events `'sources'`.

```qex
over('holds', edge('shares') / dst(field('shares')))                          # institutional ownership
over('holds', edge('shares') / dst(field('shares')) > 0, how='count')         # the number of holders
over('holds', edge('value'), to='manager')                                    # each manager's book
over('trades', edge('buy') * edge('ceo_cfo'), how='sources', window=63)       # CEOs and CFOs who bought in 63 sessions
over('trades', edge('value') * edge('sell'), window=1)                        # the dollars insiders sold, known today
```

`how='sources'` counts people, not trades: an insider who bought on three days in the window counts once.

Count with a condition, not a bare `1`: a snapshot's edges include the positions that ended.

### known

<p class="sig"><code>known(m)</code></p>

A per-snapshot source value day by day: each source's current snapshot's value. This is where sources can be
compared: `rank(known(m))` ranks each manager among the managers current that day.

```qex
let book = over(edge('value'), to='manager') in over('holds', edge('shares') * src(rank(known(book))))
```

Without `known` the rank is refused, with a message that says to add it:

```
rank(over('holds', edge('value'), to='manager')) compares holds's sources across one period's snapshots, which are
not all known on one day: write it on known(...), which compares the sources current each day
```

## Point in time

- `over(e)` and `known(m)` use current snapshots only.
- A snapshot's own values (its edges, its totals, its change from the one before) are known when it is.
- **A comparison across sources is not.** On the day one 13F is filed, most of the quarter's others are not in. So
  `rank`, `zscore` and the other cross-sectional operators are refused on per-snapshot values and allowed on
  `known(...)`.

## Adjusted prices

The look-ahead check follows a value through a relation. `dst(close())` is an adjusted level on each edge, and an
adjusted level folds in the stock's later splits and dividends, so it is refused wherever it would be without the
relation: as an alpha's value, compared across stocks, or added up across a manager's stocks. Use a price as traded
for dollars, or a ratio over time.

```qex
over('holds', edge('shares') * dst(field('price')))                      # dollars held, at the quarter's end
over('holds', edge('shares') * dst(close() / delay(close(), 63)))        # shares weighted by the quarter's return
```

## A worked example

Two managers, one stock with 1,000 shares outstanding. A holds 100 shares at the end of March and files on 15
April; it holds 60 at the end of June and files on 14 July. B holds 200 at the end of March and files on 5 May.

| Day | `over('holds', edge('shares') / dst(field('shares')))` | Why |
|---|---|---|
| 14 April | missing | no 13F is known yet |
| 15 April | 0.10 | A's March 13F is known |
| 5 May | 0.30 | and B's |
| 14 July | 0.26 | A's June 13F replaces its March one; B's March still counts |

## Recipes

The stock-level 13F and insider fields a data vendor would hand over are each one line here, with every choice
(a threshold, a window, who counts) written where it can be changed.

```qex
# holders' concentration: the Herfindahl index of the stakes
let s = edge('shares') / dst(field('shares')) in over('holds', s ** 2) / over('holds', s) ** 2

# the change in ownership over the holders' latest quarter
let s = edge('shares') / dst(field('shares')) in over('holds', s - prev(s))

# breadth: managers that started holding less those that stopped, over those holding before
let n = edge('shares') in (over('holds', (n > 0) & (prev(n) == 0), how='count') - over('holds', (n == 0) & (prev(n) > 0), how='count')) / over('holds', prev(n) > 0, how='count')

# the share of the holding in the hands of fast traders (the top third by four-quarter turnover)
let s = edge('shares') / dst(field('shares')), book = over(edge('value'), to='manager'), traded = over(abs(s - prev(s)) * dst(field('mcap')), to='manager'), turn = ts_mean(traded / ((book + delay(book, 1)) / 2), 4) in over('holds', s * src(rank(known(turn)) > 2 / 3)) / over('holds', s)

# officers and directors who bought on the open market in the last six months, each counted once
over('trades', edge('buy') * (edge('ceo_cfo') + edge('officer') + edge('director')), how='sources', window=126)

# net insider buying in dollars over a quarter, as a share of market cap
over('trades', edge('value') * (edge('buy') - edge('sell')), window=63) / field('mcap')
```

## A longer one: crowding

Each holding as a share of the company, capped at 5%, weighted by how fast its manager trades (turnover over four
quarters, ranked among the managers current each day, cubed) and how concentrated the manager is:

```qex
let stake  = edge('shares') / dst(field('shares')),
    val    = edge('value'),
    book   = over(val, to='manager'),
    w      = val / src(book),
    hhi    = over(w ** 2, to='manager'),
    traded = over(abs(stake - prev(stake)) * dst(field('mcap')), to='manager'),
    turn   = ts_mean(traded / ((book + delay(book, 1)) / 2), 4),
    weight = rank(known(turn)) ** 3 * rank(known(hhi))
in over('holds', min(stake, 0.05) * src(weight))
```
