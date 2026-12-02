# Relations: the design, and how it was checked

[The functions and their examples →](../language/ops/relations.md)

## Why

A panel indexed by date and stock cannot hold a fact about a manager, a stock and a quarter together. The usual way
round that is to add such facts up in the data layer: "the fraction of each stock held by institutions" fits the
panel. But every such field freezes choices (which managers, what weights, what window) where no expression can
change them. A relation brings the facts themselves into the language, and the expression does the adding up.

qex 0.25 did this with two kinds of relation (snapshots and events), four kinds of value and six functions. 0.26
replaces that with one model that has fewer ideas and covers more.

## The model

1. **One table shape.** Every relation is a table of edges: `source`, `target`, `asof`, `known`, `until`, `prev`,
   and numeric attributes. An edge counts on date d when `known <= d < until`. A loader fills the columns; the
   language never asks what kind of dataset it was.
2. **Two kinds of value.** A node value is a number per node per date; a node is a stock or one of the relation's
   sources. An edge value is a number per edge.
3. **Five functions.** `edge`, `dst`, `src`, `prev`, `over`.
4. **Four arguments do the rest.** `at='now'` on `dst` and `src` reads a node's number on the date being evaluated.
   A count on `prev`, and `prev` on a source's number, step back by filings. `where=` on `over` says which edges
   take part. `how=` has `min`, `max`, `median`, `std` and `targets` beside `sum`, `count`, `mean` and `sources`.

What 0.25 had that is gone: the per-quarter kind of value, indexed (quarter, manager); the function `known`, which
laid it out by date; and the split between snapshots and events, with its table of which function worked on which.

## Point in time

Three rules, and no other, keep an expression from seeing the future:

- an edge counts from its `known` session, never before;
- an edge's `prev` never names an edge that became known later than the edge itself (the loader leaves it empty);
- a number read with the default `at='edge'` is read on the edge's own date (`asof` for a stock's number, `known`
  for a source's), and one read with `at='now'` is the date's own.

The test of it: choose a date, remove every edge that became known after it and empty every `until` after it. No
output on or before the date may change. This runs on six dates of the toy for every one of the 77 questions and
for the crowding score.

## Loaders

`Relation.from_frames` is for a dataset of periodic filings, as a data layer writes 13F: a table of holdings
(manager, quarter, stock, attributes) and a table of filings (manager, quarter, the session known). It sets, for
each edge:

- `asof`: the quarter's end; `known`: the filing's;
- `until`: the earliest `known` among the same manager's filings for later quarters, or 201 days after the
  quarter's end, whichever comes first;
- `prev`: the edge of the same manager and stock for the quarter before; `zero` where the manager filed for that
  quarter without the stock; empty where it did not file. A manager has filed for the quarter before only if that
  filing became known on or before this one;
- a closing edge, with every attribute 0, for each stock in the manager's filing for the quarter before and not in
  this one.

`Relation.from_events` is for dated events (insider trades): `asof = known`, no `until`, no `prev`.
`Relation.from_table` and `from_csv` take a table already in the relation's shape. Customers, analyst estimates,
ideas and cross-holdings fit the same columns; their loaders belong to whoever has the data.

A relation says what its ends are called (`declare`, or by being constructed), so that the kinds in an expression
can be checked when it is parsed, before any data is read.

## How it is computed

- **An edge value that does not change** (no `at='now'` in it) is one number per edge. For `sum`, `count`, `mean`,
  `sources` and `targets`, an edge comes in on its `known` session and goes out on the first session on or after
  its `until`, or after `window` sessions; a compensated running total along the dates gives every date.
- **`min`, `max`, `median`, `std`**, and **any value read with `at='now'`**, are worked out date by date on the
  edges that count that date, about a million of the 35 million for 13F. A value read with `at='now'` is never a
  table: there would be a column per edge for every date.
- **`prev` on a source's number** finds, for each date and source, the row of its `n`-th latest update and reads
  the number on the row before.
- Sums are in 64-bit floats whatever the edges are stored in. A data layer's relation is stored in 32 bits by
  default (`dtype=`), a table given directly in 64.

## How it was checked

**The contract is a set of examples.** The specification this was built from carries a pandas reference model and,
made from its own text, a file of test cases: nine toy relations, 70 worked examples with their expected outputs,
3 sets of expressions that must be equal, 22 that must be refused when parsed, 4 that 0.25 refused and must now
run, and 77 common questions (of 13F holdings, insider trades, analyst estimates, alpha capture, customer links,
peers, cross-holdings and industry segments) that must each parse, evaluate and be about the right set. All of it
is `tests/test_relations_spec.py`, with the identities and the look-ahead test above.

**Against 0.25 on real data**: 35,132,370 13F edges (9,384 managers, 35 quarters) and 2,323,416 insider trades, on
2,587 dates by 17,093 stocks.

| What | Result |
|---|---|
| Edges loaded | the same count as 0.25 for both relations |
| Ownership, number of holders, the largest tenth of managers, both insider recipes | equal to 0.25 on every date and stock, to the last bit |
| Conviction, with `where=val != 0` | equal to 0.25; a stock that is never a target is now missing where 0.25 gave 0 |
| A manager's book, concentration and similarity to the market | equal to 0.25's `known(...)` on every date and manager |
| Net new holders, change in ownership, dollars traded | equal to 0.25 once 0.25's links to a 13F that became known later are put back (below) |
| Holder concentration | equal but for rounding: the relative difference is at most 2e-12 where ownership is above 0.1% (the edges are added up in a different order) |
| Turnover over four filings | equal to 0.25 (to 4e-15) wherever a manager's filings are consecutive and in order |
| The crowding score | correlation 0.991 with 0.25's across 9.2 million stock-days; rank correlation 0.994 on a day |

**0.25 looked ahead in one case, and this does not.** Where a manager's 13F for a quarter became known after its
13F for the next quarter (917 of 167,416 filings), 0.25 still used the late one as the previous holding of the
earlier-known one: 244,286 of the 35 million edges. Those edges now have no `prev`. That is the whole difference in
the three recipes that use `prev` on an edge.

**`prev` on a manager's number is not 0.25's `delay` in three cases.** 0.25's `delay(m, 1)` was the previous
calendar quarter. `prev(m)` is the manager's number on the session before its latest filing became known. They
differ where a manager skips a quarter (726 filings), files two quarters on the same day (5,619), or files after
the previous 13F has stopped counting (6,765). And `prev(m)` keeps its number after a manager's last 13F stops
counting, where 0.25 was missing; nothing reads it there, because the manager has no edge that counts.

**Timings** on that data, one expression at a time: ownership 3 s (4 s in 0.25); the 56-operator crowding score
22 s (14 s); a sum of a value read with `at='now'` into managers 44 s; two links 101 s; `max` 17 s; each insider's
count over 126 sessions 9 s. `median` takes 5 minutes: it sorts the edges that count on every date, and is the one
to make faster.

**32-bit storage.** Storing the 13F edges in 64 bits instead of 32 changes ownership by at most 1.2e-7 in relative
terms where ownership is above 0.1%. A ratio of two sums remains unreliable where both are rounding dust (a stock
whose every holding has been sold): filter on the ownership itself.

## What it does not do

- The top k edges of a node, or a rank among one node's edges. `how='max'` gives the top one and a threshold in
  `where=` a top group; an exact top k is an attribute from the loader.
- A stock-by-stock table derived from a relation (nearest neighbours by overlap of holders). Build it outside and
  load it as a stock-to-stock relation. A sum through shared sources needs no such table: it is two `over` steps.
- Chains of any length and ownership cycles: each `over` is one link.
- A mean over many filings without writing each `prev` term.
- A number read on a date other than the edge's `asof`, its `known`, or the date being evaluated. So "the return
  over the calendar quarter after a 13F's quarter" is not written; the return of the trades since they became
  known is, and it is the one that could have been traded on.
- A value about sources is a table of dates by sources: for 100,000 insiders that is large (about 2 GB for ten
  years of dates).
