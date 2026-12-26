# Guide to this repository

Replication of "The Overnight Return, One More Anomaly": pooled correlations and
regressions of intraday on overnight and lagged stock returns (Exhibits 1-5).
Experiments 1-4 have not been run on market data yet; see `results/RESULTS.md`.

## Layout

- `src/config.py`: all parameters
- `src/returns.py`, `src/size.py`: returns, lags, winsorization, capitalization
- `src/panel.py`: `load_panel(period)`, the shared input of all experiments
- `src/statistics.py`: correlations and pooled OLS for the 19 samples
- `src/paper_results.py`, `src/report.py`: reported values, verdicts, tables, figures
- `data/data_loader.py`: the only place that loads market data
- `exp/`: `universe.py`, `exp1.py` to `exp4.py`

## Commands

```bash
pip install -r requirements.txt
python -m pytest -m "not market_data"   # offline
python -m pytest                        # needs the API keys
python -m exp.universe
python -m exp.exp1                      # exp2, exp3, exp4: full paper configuration
```

## Conventions

- Parameters live only in `src/config.py`, each with meaning, unit and source.
- API keys are read from the environment or an uncommitted `.env`.
- Downloads and panels are cached in the system's temporary directory under
  `overnight_return_cache`; delete it after changing the loader, the returns or the
  size code. Never commit market data or series derived from it.
- Unit tests use simulated bars. Tests of real data are marked `market_data`.
- Rerunning an experiment overwrites its files in `results/`. The numbers and
  verdicts in `results/RESULTS.md` must be checked against them and updated by hand.
