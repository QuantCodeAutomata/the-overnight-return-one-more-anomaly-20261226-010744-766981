"""Pooled correlations and pooled OLS for the paper's 19 samples."""

from collections.abc import Iterator

import numpy as np
import pandas as pd
from scipy import stats

from src import config

CHUNK_ROWS = 1_000_000


def iter_samples(
    frame: pd.DataFrame, by_size: bool = True
) -> Iterator[tuple[str, str, np.ndarray]]:
    """Yield (exchange, size group, row mask) in the order of the paper's exhibits."""
    yield "All Stocks", "All", np.ones(len(frame), dtype=bool)
    for exchange in config.EXCHANGES:
        rows = (frame["exchange"] == exchange).to_numpy()
        yield exchange, "All", rows
        if by_size:
            groups = frame["size_group"].to_numpy()
            for number, label in enumerate(config.SIZE_GROUPS, start=1):
                yield exchange, label, rows & (groups == number)


def correlation_table(frame: pd.DataFrame) -> pd.DataFrame:
    """Correlations of ON_t with ID_t, ID_{t-1} and ON_{t-1} (paper, Exhibit 1)."""
    rows = []
    for exchange, group, mask in iter_samples(frame):
        row = {"exchange": exchange, "size": group, "n": int(mask.sum())}
        overnight = frame["ON"].to_numpy(dtype=float)[mask]
        for column in ("ID", "lagID", "lagON"):
            # scipy.stats.pearsonr
            result = (
                stats.pearsonr(overnight, frame[column].to_numpy(dtype=float)[mask])
                if mask.sum() > 2 else None
            )
            row[column] = result.statistic if result else np.nan
            row[f"p_{column}"] = result.pvalue if result else np.nan
        rows.append(row)
    return pd.DataFrame(rows)


def pooled_ols(
    dependent: np.ndarray,
    regressors: np.ndarray,
    names: list[str],
    clusters: np.ndarray | None = None,
) -> dict[str, float]:
    """Pooled OLS with an intercept and conventional standard errors.

    Moments are accumulated in chunks, so memory does not grow with a copy of
    the design matrix; the results equal statsmodels OLS. Returns the
    coefficients under their names, ``t_<name>``, ``r2`` and ``n``. With
    ``clusters``, ``tc_<name>`` holds t-statistics clustered by that key.
    """
    n, k = len(dependent), regressors.shape[1] + 1
    if len(names) != k - 1:
        raise ValueError("one name per regressor is required")
    if n <= k:
        raise ValueError(f"{n} observations cannot identify {k} coefficients")
    # Regressors are centred and scaled for conditioning, then mapped back.
    mean, scale = regressors.mean(axis=0), regressors.std(axis=0)
    if (scale == 0).any():
        raise ValueError("a regressor is constant")
    y_mean = dependent.mean()
    xx, xy, yy = np.zeros((k - 1, k - 1)), np.zeros(k - 1), 0.0
    for i in range(0, n, CHUNK_ROWS):
        x = (regressors[i:i + CHUNK_ROWS] - mean) / scale
        y = dependent[i:i + CHUNK_ROWS] - y_mean
        xx += x.T @ x
        xy += x.T @ y
        yy += y @ y
    slopes = np.linalg.solve(xx, xy)
    rss = yy - slopes @ xy
    sigma2 = rss / (n - k)
    inverse = np.linalg.inv(xx)
    # Linear map from (mean-adjusted intercept, scaled slopes) to the raw coefficients.
    transform = np.zeros((k, k))
    transform[0, 0] = 1.0
    transform[0, 1:] = -mean / scale
    transform[1:, 1:] = np.diag(1.0 / scale)
    beta = transform @ np.concatenate([[y_mean], slopes])
    bread = np.zeros((k, k))
    bread[0, 0] = 1.0 / n
    bread[1:, 1:] = inverse
    errors = np.sqrt(np.diag(transform @ (sigma2 * bread) @ transform.T))

    labels = ["const", *names]
    result = {**dict(zip(labels, beta)), **{f"t_{a}": b / s for a, b, s in zip(labels, beta, errors)}}
    result.update(r2=1.0 - rss / yy, n=n)
    if clusters is not None:
        codes, unique = pd.factorize(clusters)
        scores = np.zeros((len(unique), k))
        for i in range(0, n, CHUNK_ROWS):
            x = (regressors[i:i + CHUNK_ROWS] - mean) / scale
            residual = dependent[i:i + CHUNK_ROWS] - y_mean - x @ slopes
            design = np.column_stack([np.ones(len(x)), x]) * residual[:, None]
            for j in range(k):
                scores[:, j] += np.bincount(codes[i:i + CHUNK_ROWS], design[:, j], len(unique))
        groups = len(unique)
        correction = groups / (groups - 1) * (n - 1) / (n - k)
        covariance = correction * bread @ (scores.T @ scores) @ bread
        robust = np.sqrt(np.diag(transform @ covariance @ transform.T))
        result.update({f"tc_{a}": b / s for a, b, s in zip(labels, beta, robust)})
    return result


def regression_table(
    frame: pd.DataFrame,
    names: list[str],
    by_size: bool = True,
    cluster_by_date: bool = False,
) -> pd.DataFrame:
    """Pooled OLS of ID_t on the ``names`` columns for each of the paper's samples."""
    rows = []
    dates = frame["date"].to_numpy()
    for exchange, group, mask in iter_samples(frame, by_size):
        row = {"exchange": exchange, "size": group}
        if mask.sum() > len(names) + 1:
            sample = frame.loc[mask, names].to_numpy(dtype=float)
            dependent = frame["ID"].to_numpy(dtype=float)[mask]
            clusters = dates[mask] if cluster_by_date else None
            row.update(pooled_ols(dependent, sample, names, clusters))
        else:
            row.update(n=int(mask.sum()))
        rows.append(row)
    return pd.DataFrame(rows)
