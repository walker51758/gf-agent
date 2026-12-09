# Full-cache operator coverage and data quality

Comparison of the local search caches: the old 60-stock default at
`git_ignore_folder/gf_quant/search_cache` and the CSI All Share cache at
`git_ignore_folder/gf_quant/search_cache_csi_all_share_2020_2024`.

Every figure below was measured against those two directories on this machine,
through the project's own loading, operator and gate code. The measurement
scripts and their raw output are listed at the end.

## The two caches side by side

| | old default | full cache |
|---|---|---|
| stocks | 60 | 5,192 |
| trading days | 1,212, 2020-01-02 to 2024-12-31 | 1,212, the same dates |
| index behind the names | CSI 300 + CSI 500 | CSI All Share (000985) |
| CITIC level-1 groups present | 30 of 30 | 30 of 30 |
| names carrying an industry label | 60 of 60 | 5,192 of 5,192 |
| fields offered to the factor prompt | 68 | 68 |
| size on disk | 6.9 MB | 488 MB |

The two calendars are the same 1,212 dates, and the 60 old names are a strict
subset of the 5,192. A price comparison over the shared names and shared dates
found four names whose price levels differ between the caches. For one of them
(002422.XSHE) the daily returns differ as well, on one day, by 0.29 percentage
points; for the other three the levels differ by a constant factor and the
returns still agree. The two caches therefore describe the same market while
not being interchangeable at the price level, so a number computed on one
should not be read as the same series as a number computed on the other.

## What the expansion changes, and what it leaves alone

The field vocabulary does not move. Both caches offer the same 68 fields
(12 direct, 55 financial, plus the industry field), and both are missing the
same seven fields the executor knows about: `floatshare`, `fmv`, `high`,
`low`, `open`, `totalshare`, `yclose`. Expansion adds names, not fields.

The number of usable dates does not move either. Every expression that
computed produced a rank-IC observation on all 1,207 dates of the window, on
both caches, and the minimum cross-section of 10 never bound anywhere. Two
exceptions belong in the open: on the old cache the industry rank expression
produced an empty spread on every date, and the expression reading the
`close` panel could not be computed at all. Where a spread existed, it held
1,211 observations on both caches, against the 483 the observation gate asks
for.

What moves is the depth of every cross-section, and with it the industry
operators.

## Industry operators: the measured difference

Group size is the whole story. The old cache spreads 60 names over 30
industries, so the typical industry holds two names and on every one of the
1,212 days at least one industry holds exactly one name. The full cache never
drops below nine names in any industry on any date.

Three medians of the group size describe it, and they answer different
questions. The stock-day median asks how many names a typical name shares its
industry with on a typical day. The group-day median asks how many names a
typical industry holds on a typical day, counting each industry once per day.
The third takes the median across days of the day's median group size.

| | old 60 | full 5,192 |
|---|---|---|
| stock-day median group size | 2 | 226 |
| group-day median group size | 2 | 114 |
| median across days of the day's median group size | 2 | 116.5 |
| smallest group on any date | 1 | 9 |
| days with a one-name industry | 1,212 of 1,212 | 0 |
| distinct values in the whole `cs_industry_rank` panel | 4 | 117,946 |

The two caches also differ sharply in how much of the industry rank carries
information. A name alone in its industry always scores 0.5, so every
one-name industry contributes one constant cell.

| | old 60 | full 5,192 |
|---|---|---|
| `cs_industry_rank` cells holding exactly 0.5 | 36,263 of 70,439 non-empty | 36,360 of 5,571,071 non-empty |
| as a share of all panel cells | 49.9% of 72,720 | 0.58% of 6,292,704 |
| `cs_industry_zscore` cells lost to one-name industries | 5,067 | 0 |
| `IndusProp` cells holding exactly 1.0 | 5,067 of 70,439 non-empty | 0 of 5,570,806 non-empty |
| as a share of all panel cells | 7.0% of 72,720 | 0% of 6,292,704 |

Half of all industry-rank values in the old cache are the constant 0.5. That
collapses the factor to four distinct values across the whole panel, and the
top-20% leg of the long-short selection ends up empty on every date.
`cs_industry_zscore` loses 7.2% of its cells to one-name industries, and
`IndusProp` returns exactly 1.0 for every name that happens to be alone in
its industry.

## Gate verdicts through the project's own gate

The two gates in force are `coverage` and `observations`. Thresholds:
coverage at least 0.9387 for price-volume factors and 0.9774 for fundamental
ones, observations at least 483. The window used was 2020-01-02 to
2024-12-31 with a five-day label horizon.

| operator | old 60 | full 5,192 |
|---|---|---|
| `cs_industry_rank(adjclose, industry)` | **rejected**, 0 spread observations | passes |
| `cs_industry_demean(adjclose, industry)` | passes | passes |
| `cs_industry_zscore(adjclose, industry)` | **rejected**, coverage 0.9270 against 0.9387 | passes, coverage 0.99965 |
| `IndusProp(income__revenue, industry)` | passes | passes |
| `DeltaProp(income__revenue, industry)` | passes | passes |
| `A2B(income__net_profit, balance__total_equity)` | passes | passes |
| `cs_rank(close)` | **error**, the panel cannot be read | passes |

The expansion improves the industry family, and not by a small margin. On the
old cache the industry rank expression cannot produce a tradable spread on any
date, and the industry z-score misses the coverage bar. On the full cache both
produce full observations on all 1,211 days.

## A broken panel the expansion repairs

The old cache's `close.parquet` is a leftover. It holds 19,046 rows for 40
names covering 2024-09-23 to 2026-09-21, in a layout with a `close` column
instead of the `value` column every other panel uses. The loader asks for
`value` by name and the read fails with `ArrowInvalid`.

The availability check behind the factor prompt only looks at whether the file
exists. The old cache therefore advertises `close` to the model, and every
expression naming it dies at evaluation. The full cache's `close.parquet` is
the ordinary layout: 5,572,690 rows, 5,192 names, the full grid.

## The strategy-side industry operators stay closed

The portfolio-side industry settings (industry neutralisation, industry weight
cap, industry deviation cap) require an injected symbol-to-industry map. The
search chain never injects one: the proposal prompt deliberately leaves those
settings out, and the chain builds a bare signal specification. Opening them
is refused when the specification is built, whatever the cache holds.

Feeding the real industry map from each cache into the real operator, with its
default three-name floor, shows what the map's depth does once it is present:

| | old 60 | full 5,192 |
|---|---|---|
| cells actually neutralised | 8.8% | 99.997% |
| names neutralised per date (median) | 6 of 59 | 4,703 of 4,703 |
| industries below the three-name floor | 28 of 30 | 0 of 30 |

On the old cache the operator is close to a no-op: 28 of the 30 industries are
too thin to neutralise and pass through untouched.

## Membership: the daily rule and the union rule

The full cache's universe is the union, every name that was an All Share member
on at least one day of the window. That union is exactly the 5,192 names with
prices: no name has a price without ever being a member, and no member lacks a
price.

The counts below come from the daily membership table, and each is a set
difference, so the definition matters more than the number:

| membership fact | definition | count |
|---|---|---|
| opening set | members on the first day, 2020-01-02 | 3,471 |
| terminal set | members on the last day, 2024-12-31 | 4,941 |
| union | members on at least one day | 5,192 |
| present every day | members on all 1,212 days | 3,087 |
| in the terminal set but not the opening set | joined and stayed | 1,704 |
| in the union but not the opening set | joined at some point, including those who later left | 1,721 |
| in the opening set but not the terminal set | left and did not come back | 234 |
| in the union but not the terminal set | departed during the window, including those who had not joined at the start | 251 |

The two pairs differ by 17 names each, and they are the same 17 names: names
that joined during the window and left again before the end. The cache's own
manifest records 1,704 and 251, with these definitions.

The readers apply no membership filter, so the local cross-section is the
union: a median of 4,703 names with a bar, against 4,276 under a daily
membership rule. The gap of 437 names a day is 9.3% of the cross-section.

That choice makes no difference to the industry operators. Under the union
rule the full cache has 30 industries a day, no one-name industry and a median
largest industry of 520 names; under the daily rule the same holds with a
median largest industry of 462. The old cache has a one-name industry on all
1,212 days under either rule. The union does widen the benchmark, which is the
equal-weighted mean of the cached universe, and it puts the 1,704 names that
had not joined the index yet and the 251 that had left it into the
cross-section.

## Financial disclosure dates

Both caches store one row per name, report period and field, and the stored
date is the announcement date of the newest version of that report period. The
first release is not kept. The gap from the period end to the stored date:

| | old 60 | full 5,192 |
|---|---|---|
| median lag | 416 days | 418 to 422 days |
| 95th percentile lag | 848 days | 850 days |
| longest lag | 1,550 days | 3,405 days |
| rows more than a year late | 99.9% | 99.1% |
| newest visible report period, any date | 6 quarters old | 6 quarters old |

Ping An Bank's 2019 third-quarter revenue is stored with the date 2020-10-22
and the value 102,958,000,000 in both caches, while the report was first
published on 2019-10-22.

The direction of this defect is worth stating plainly. The stored date is
later than the first release, so a figure becomes visible after it was public.
Nothing was found that gives access to a figure before it was public. What the
late dates cost is coverage and freshness. On 2020-01-02, 4,437 of the 5,192
names have any revenue value under the stored dates, against 5,114 under the
statutory filing deadlines, so 677 names are missing that quarter; by
2021-01-04 it is 4,743 against 5,191. The vendor endpoint can return the first
release instead of the newest version; a pull that asks for it would store the
release date and the release value, and the stored value would change for every
figure that was later restated.

## Data quality: what is a market fact and what is not

| | old 60 | full 5,192 |
|---|---|---|
| price panels: empty, infinite or negative values | 0 | 0 |
| duplicate date-and-name rows | 0 | 0 |
| grid fill of the price panels | 96.9% | 88.6% |
| `mv` values empty in the file | 0 | 2,228 (0.04%) |
| `pb` values empty in the file | 0 | 2,228 (0.04%) |
| `pb` values negative | 0 | 40,946 (0.73%) |
| `pe` values empty in the file | 0 | 2,228 (0.04%) |
| `pe` values negative | 3,762 (5.3%) | 1,101,847 (19.8%) |
| `ps` values empty in the file | 0 | 2,842 (0.05%) |
| `ps` values negative | 0 | 4,436 (0.08%) |
| zero volume and amount rows | 49 (0.07%) | 13,309 (0.24%) |

Reading these:

- The empty price-panel cells in the full cache are history, not bad data. A
  name that listed later or was delisted simply has no bar on those days.
- Every negative ratio in both caches sits on a name with a positive market
  value, and the denominator implied by dividing that market value by the
  ratio is negative. That is an internal consistency check on the sign: it is
  what a negative earnings or book value looks like, and it is not a check
  against the filings. The magnitudes vary widely, from a median absolute
  value of 25.5 on the full cache's price-earnings ratios to a maximum of
  3,732,651, which is what a near-zero earnings denominator produces. The old
  cache's 60 large-cap names carry no negative price-to-book or price-to-sales
  values at all.
- The zero volume and amount rows are the vendor's own convention for a day
  without trades, and the cache keeps them as real observations. Any rolling
  mean or ratio over amount therefore reads a no-trade day as a zero rather
  than as a gap. That is a hazard for the operators rather than a defect in
  the numbers, and it is present in both caches.
- The empty `mv`, `pb`, `pe` and `ps` values are vendor gaps at a rate of
  0.04% to 0.05%.

## Daily return outliers

Measured on the adjusted close of each cache over the window:

| | old 60 | full 5,192 |
|---|---|---|
| moves above 10.5% | 125 | 33,476 |
| moves above 20.5% | 0 | 223 |
| moves above 30% | 0 | 108 |
| moves above 100% | 0 | 5 |
| largest move | 20.0% | 488.4% |

Of the 223 moves above 20.5% in the full cache, 153 fall within the first five
bars of that name's own history, which is the window in which a new listing on
the growth boards carries no daily price limit. The remaining 70 sit on
consecutive trading days with no gap before them, and the adjustment factor
between the adjusted and the unadjusted price is unchanged across each of
them, so nothing in the adjustment is creating or hiding the move.

Two of those 70 show where the adjustment's blind spot is. For 000995.XSHE on
2020-12-16 and 000792.XSHE on 2021-08-10 the adjusted price equals the
unadjusted price on every one of the 1,212 days, and the price moves by 315%
and 306% on consecutive trading days. A name that has had dividends or splits
carries a varying adjustment factor over the window, as 000001.XSHE does
(0.769 to 0.900 across seven distinct values). These two carry none at all, so
the vendor applied no pre-adjustment to them and a price reset of that size
sits in the series as a raw jump. Whether each of these two is a corporate
action or a vendor error cannot be settled from the cache alone. The old
cache, whose 60 names are large caps with no such event, has no move above
20.5% at all.

## The launcher sample

`mcts_viewer.bat` formerly read `git_ignore_folder/gf_quant/search_test/round_2223_expanded/cache`,
a 60-name sample with a different window: 2020-09-18 to 2026-09-18, 1,455 days,
no `close` panel, and an industry file carrying only 20 of the 30 CITIC
level-1 groups. The missing groups are CI11, CI20, CI23, CI24, CI25, CI31,
CI32, CI34, CI43 and CI70. The groups that are present hold between one and
ten names.

On that sample the industry operators are in worse shape than on the 60-name
production cache, because ten industries are simply absent and the rest are
thin. Its availability report correctly lists `close` as absent, offering 67
fields against the other two caches' 68. The launcher now reads the full
cache.

## What stays constrained whatever the data does

- The seven direct fields the executor accepts and no cache carries.
- The portfolio-side industry and style settings, which need injected maps the
  chain does not provide.
- Universe screens. Listing age, liquidity and turnover screens, suspension
  state and ST or delisting status are not applied by the readers; the full
  cache's own manifest lists them as data rather than as filters.
- The benchmark is the equal-weighted mean of the cached universe, not an
  index, even though nine index series sit in the full cache.
- Financial freshness, six quarters stale at the median in both caches.

## Cost of running on the larger cache

Times for one factor expression evaluated through the project's local factor
evaluator on the 2020-01-02 to 2024-12-31 window. This is the factor
evaluation step, not the strategy candidate backtest.

| | old 60 | full 5,192 |
|---|---|---|
| factor expression evaluation | 5 to 13 s | 15 to 46 s |
| artifact size per accepted factor | 48 KB to 177 KB | 3.9 MB to 55 MB |

The first expression in each set also paid the one-off load of the panels from
disk; later expressions on the same evaluator reuse them. The artifact
growth is the larger practical effect: a run that accepts several factors
writes hundreds of megabytes of artifacts.

## Evidence

Scripts and their raw output are under
`temp/preserve/operator_coverage/`, each script beside the JSON it wrote:

- `phase_a.py` and `phase_a_manifest_industry.json`: manifests, calendars,
  industry coverage, the comparison of the two name sets.
- `phase_b.py` and `phase_b_operator_run.json`: the operator run over both
  caches on identical dates, with the real worker engine.
- `phase_c0_schemas.json`: the parquet layout of every file in both caches.
- `phase_c1.py` and `phase_c1_loader_fields.json`: every advertised direct
  field through the real loader, and the broken `close` panel.
- `phase_c2.py` and `phase_c2_quality.json`: per-panel quality and the
  cross-cache price comparison.
- `phase_d.py` and `phase_d_membership.json`: the union rule against the
  daily membership rule.
- `phase_e.py` and `phase_e_degeneracy.json`: industry group sizes and
  operator degeneracy.
- `phase_f.py` and `phase_f_disclosure.json`: disclosure lags, coverage and
  the Ping An Bank instance.
- `phase_g.py` and `phase_g_fields_coverage.json`: the availability report
  from the project's own field catalogue, and the statutory-deadline coverage
  counterfactual.
- `phase_h.py` and `phase_h_strategy_industry.json`: the portfolio-side
  neutralisation simulation.
- `phase_i.py` and `phase_i_viewer_sample.json`: the launcher sample's
  industry coverage.
- `phase_j.py` and `phase_j_project_evaluator.json`: the end-to-end run
  through the project's own factor evaluator.
- `phase_k.py`, `phase_k_gate_verdicts.json` and `phase_k_log.txt`: the gate
  verdicts and the run log behind them.
- `phase_l.py` and `phase_l_spread_selection.json`: why the industry rank
  produced no spread on the old cache.
- `phase_m.py` and `phase_m_closeout.json`: group-size denominators,
  membership set identities, exact-value denominators.
- `phase_n.py` and `phase_n_ratio_return_checks.json`: ratio magnitudes and
  return outlier counts.
- `phase_o.py` and `phase_o_return_outlier_context.json`: how many of the
  extreme moves fall in a new listing's first five bars.
- `phase_o2.py` and `phase_o2_return_context.json`: the suspension gap and the
  adjustment factor on each of the remaining moves.
- `phase_p.py` and `phase_p_return_counts.json`: return outlier counts and
  the adjustment factor of the two named names.
