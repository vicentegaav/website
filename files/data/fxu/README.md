# FXU: Exchange rate uncertainty indices from local language news

Version 1.0, built 2026-11-30.

Daily, weekly, and monthly indices of exchange rate uncertainty for Argentina,
Brazil, Chile, Colombia, Mexico, and Peru, built from Spanish- and
Portuguese-language local newspapers. The construction and validation are
described in:

> García Averell, Vicente (2026). "Measuring Exchange Rate Uncertainty from
> Local Language News." Working paper, London Business School.

Please cite the paper when using these data.

## What the index measures

Each risk-related article (an article from a country's local newspapers that
mentions risk, uncertainty, or volatility) receives a probability that it
expresses uncertainty about the outlook for that country's currency, from a
multilingual classifier described in the paper. For each newspaper and day,
the average probability is divided by that newspaper's own average over
2010-2019; FXU is the equal-weighted average across the newspapers active that
day, times 100.

- **100 is each country's normal level** (2010-2019). A value of 200 means local
  newspapers devote twice their usual share of risk-related reporting to
  currency uncertainty.
- **Levels are comparable within a country over time, not across countries.**
- FXU is a share of risk-related reporting, not a count. The `n_articles`
  column gives the number of risk-related articles behind each observation;
  observations built from few articles are noisier.
- **Days without risk-related articles are absent, not zero.** Weekly and monthly
  values average the available days.

## Files

| File | Contents |
|---|---|
| `fxu_daily.csv` | One row per country and day |
| `fxu_weekly.csv` | One row per country and week (weeks start on Monday) |
| `fxu_monthly.csv` | One row per country and month (dated the first of the month) |
| `fxu_monthly_wide.csv` | Monthly FXU, one column per country |
| `SHA256SUMS.txt` | Checksums of the files above |

Columns:

| Column | Description |
|---|---|
| `date` | Day; Monday of the week; or first day of the month |
| `country`, `currency` | Country name and ISO currency code |
| `fxu` | The index (100 = country's 2010-2019 norm) |
| `fxu_7day_mean` | Daily file only: average over the last seven days, for plotting; use `fxu` for analysis |
| `n_articles` | Risk-related articles in the period |
| `n_outlets` | Newspapers with at least one risk-related article that day (daily); the largest daily number in the period (weekly, monthly) |

## Coverage

| Country | Currency | First day | Last day | Days with data |
|---|---|---|---|---|
| Argentina | ARS | 2004-01-02 | 2026-03-11 | 7,457 |
| Brazil | BRL | 2004-01-01 | 2026-03-17 | 8,079 |
| Chile | CLP | 2004-01-02 | 2026-03-17 | 7,261 |
| Colombia | COP | 2004-01-05 | 2026-03-17 | 6,457 |
| Mexico | MXN | 2004-01-02 | 2026-03-17 | 8,047 |
| Peru | PEN | 2004-01-02 | 2026-03-17 | 5,311 |

## Sources and limitations

The underlying articles come from a licensed news database and cannot be
redistributed; this release contains only aggregate statistics. The newspaper
roster for each country is listed in the paper's appendix. The set of active
newspapers changes over time, which is why each outlet is measured against its
own norm. The classifier was trained once and applied retrospectively to the
whole sample.

## License

The indices are released under the Creative Commons Attribution 4.0
International license (CC BY 4.0): you may use and share them, including
commercially, provided you cite the paper above.

## Contact

Vicente García Averell, London Business School, vgarciaaverell@london.edu
