# The Overnight Return, One More Anomaly

Replication of the paper **"The Overnight Return, One More Anomaly"**. The text of
the paper names no authors, gives no date, and links to no code or data. Its two
samples are 2000-2005 and 1994-1999.

The paper splits the daily stock return into an overnight part (previous close to
open) and an intraday part (open to close) and reports that the two are negatively
correlated, most strongly for small firms.

**Status:** the code for all four experiments is complete and tested on simulated
bars, but no experiment has been run on market data yet, so no exhibit of the paper
is reproduced so far. See [results/RESULTS.md](results/RESULTS.md) for the reason.

## Experiments

| Command | Content | Paper |
|---|---|---|
| `python -m exp.universe` | Number of stocks and share counts by exchange | Data section |
| `python -m exp.exp1` | Correlations of the overnight return with intraday and lagged returns | Exhibits 1A, 1B |
| `python -m exp.exp2` | Intraday return on overnight and lagged returns | Exhibits 2A, 2B |
| `python -m exp.exp3` | The same regression with the S&P return added | Exhibits 3A, 3B |
| `python -m exp.exp4` | Interactions with log market capitalization | Exhibits 4, 5 |

Every experiment covers both periods. Experiments 1-4 write their estimates, a
comparison with the paper's values, and a figure to `results/`.

## Usage

```bash
pip install -r requirements.txt
cp .env.example .env              # then fill in the two API keys
python -m pytest -m "not market_data"   # tests without network access
python -m pytest                  # all tests
python -m exp.universe
python -m exp.exp1                # exp2, exp3 and exp4 in the same way
```

`./reproduce.sh` installs the dependencies and runs the tests and all experiments.

The first of experiments 1-4 downloads daily bars for the whole universe (about
8,100 stocks, 1994-2005, with and without dividend adjustment). Downloads are kept
in the system's temporary directory and reused.

## Data

- Daily bars: QuantX Dataloader (https://quantx.limex.pro/).
- Listings, share counts and splits: Massive (https://massive.com/).

The paper uses the CRSP database; `results/RESULTS.md` lists the differences.

## Layout

- `src/`: parameters (`config.py`), returns, market capitalization, panel
  construction, statistics, the paper's reported values, tables and figures
- `exp/`: one script per experiment
- `data/`: data loader
- `tests/`: pytest tests
- `results/`: aggregate tables, figures and `RESULTS.md`
