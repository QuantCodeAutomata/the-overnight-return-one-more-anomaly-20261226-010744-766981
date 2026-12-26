# Results

Paper: **"The Overnight Return, One More Anomaly"**. The text of the paper names no
authors and gives no date.

## Status

**No exhibit of the paper is reproduced yet.** The four experiments need daily open
and close prices from the QuantX Dataloader. On 2026-12-26 the TLS certificate of
`quantx-api.limex.pro` was expired (valid until 2026-12-24 23:59:59 GMT), so no
secure connection could be made and no price was loaded; it was still expired at the
last check at 05:41 UTC. There are therefore no estimates, and every metric of
Exhibits 1-5 has the verdict **not reproduced** because it was not computed, not
because it disagrees with the paper.

What was checked:

- Listings, share counts and splits load from Massive; the resulting universe is
  shown below.
- The estimators and the panel construction pass their tests on simulated bars with
  known coefficients. This verifies the code; it is not evidence about the paper's
  findings.

What was not checked:

- The bar download has never run against the live service, so it may need corrections
  on first use. Its download time for the full universe has not been measured.
- `reproduce.sh` and `python -m pytest` fail at the test that loads real bars while
  the certificate is expired. `python -m pytest -m "not market_data"` and
  `python -m exp.universe` do not need the bars.

## Universe

From `universe_summary.csv` (stocks listed on 2005-12-30 or delisted before it):

| Exchange | Stocks | Listed | Delisted earlier | Share count from listing | From a later filing | No share count |
|---|---|---|---|---|---|---|
| All | 8106 | 6584 | 1522 | 2641 | 884 | 4581 |
| NYSE | 2959 | 2639 | 320 | 2639 | 20 | 300 |
| AMEX | 968 | 782 | 186 | 2 | 123 | 843 |
| NASDAQ | 4179 | 3163 | 1016 | 0 | 741 | 3438 |

## Deviations from the paper

These describe the implementation and will apply to the results once prices load.

- **Data source.** The paper uses CRSP. Here bars come from the QuantX Dataloader and
  reference data from Massive.
- **Survivorship.** The paper uses CRSP's entire list of companies. The listing data
  used here starts in October 2003, so stocks delisted before then are missing; the
  earliest delisting in the universe is in 2003. This affects the whole 1994-1999
  sample and most of 2000-2005.
- **Security filter.** Preferred shares, notes, warrants, units, rights and
  exchange-traded funds are excluded, by type code where one exists and otherwise by
  symbol and name. The paper refers to companies and states no filter.
- **Exchange.** Each stock keeps its last known exchange for the whole sample. For
  Nasdaq stocks the exchange code is missing in this period, so stocks without a code
  and with symbols of four or more letters are assigned to Nasdaq.
- **Market capitalization.** The paper uses daily CRSP capitalizations. Here a single
  share count per stock is multiplied by the split-adjusted close, so share issues
  and buybacks are ignored. Where no share count exists or it is implausible, log
  capitalization is estimated from log price and log 21-day mean dollar volume,
  fitted within the exchange and period. This concerns 4581 of 8106 stocks, most of
  them on AMEX and NASDAQ, so size groups and interactions there rest largely on
  estimates.
- **Timing of capitalization.** The paper does not specify it. The capitalization at
  the previous close is used, so it does not contain the return being explained.
- **Size groups.** The paper does not specify the breakpoints. Daily quintiles within
  each exchange are used.
- **Winsorization.** The paper does not specify the quantiles. The 1st and 99th
  percentiles of each return series and period are used; experiment 1 also computes
  the correlations with other limits.
- **S&P return.** The paper does not name the index. The return of the SPY fund
  without dividends is used.
- **Units and logarithm.** The paper does not specify them. Returns are in percent and
  capitalization enters as the natural log of thousands of dollars.
- **Standard errors.** The paper does not specify them. Conventional pooled OLS errors
  are used; experiment 2 also saves t-statistics clustered by date.
- **Panel B of Exhibits 4 and 5.** The exhibits print "1994 - 1995", the text says
  1994-1999. The main run uses 1994-1999, and experiment 4 also runs 1994-1995.

## Not reproduced

All of the following need daily prices, which could not be loaded because of the
expired certificate described above. Once the certificate is renewed, the commands
in README.md produce them.

- **Univariate correlations of the overnight return with intraday and lagged returns
  by exchange, size group and period** (Exhibits 1A, 1B; `python -m exp.exp1`)
- **Multivariate regression of intraday return on overnight, lagged intraday and
  lagged overnight returns** (Exhibits 2A, 2B; `python -m exp.exp2`)
- **Intraday return regression augmented with the S&P market return** (Exhibits 3A,
  3B; `python -m exp.exp3`)
- **Market-capitalization interaction regressions, with and without the S&P return**
  (Exhibits 4, 5; `python -m exp.exp4`)
