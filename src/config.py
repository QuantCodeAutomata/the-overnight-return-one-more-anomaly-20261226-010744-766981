"""Experiment parameters. Each comment gives meaning, unit and source."""

# --- Sample ---------------------------------------------------------------
# Label, first and last calendar day of the two periods (paper, Data section), in
# the order of panels A and B of the exhibits.
PERIODS: tuple[tuple[str, str, str], ...] = (
    ("2000-2005", "2000-01-01", "2005-12-31"),
    ("1994-1999", "1994-01-01", "1999-12-31"),
)
# Bars for both periods come from one window, so prices share one split basis.
BARS_START: str = "1994-01-01"
BARS_END: str = "2005-12-31"
# Date of the listing snapshot; the paper gives none, last trading day of the sample.
UNIVERSE_DATE: str = "2005-12-30"
# Exchanges in the order of the paper's exhibits.
EXCHANGES: tuple[str, ...] = ("NYSE", "AMEX", "NASDAQ")
# Instrument standing in for the S&P daily return (index symbol not named in the paper).
MARKET_TICKER: str = "SPY"

# --- Variable construction ------------------------------------------------
# Returns are in percent; inferred from the size of the reported intercepts.
RETURN_SCALE: float = 100.0
# Fraction winsorized in each tail, per return series and period; the paper says
# the data are winsorized but not at which quantiles.
WINSOR_TAIL: float = 0.01
# Number of market-capitalization groups per exchange (paper, Data section).
N_SIZE_GROUPS: int = 5
# Size-group labels from smallest to largest (paper, Exhibits 1-3).
SIZE_GROUPS: tuple[str, ...] = ("Small Cap", "Cap2", "Cap3", "Cap4", "Big Cap")
# Market capitalization is divided by this before the natural logarithm, giving
# thousands of dollars; units and log base are not specified in the paper.
CAP_UNIT: float = 1_000.0
# Trailing window of the mean daily dollar volume used to estimate missing market
# capitalizations, in trading days; not part of the paper.
DOLLAR_VOLUME_WINDOW: int = 21
# Share counts implying a log capitalization further than this from the fitted
# value are treated as missing (natural-log units; 3 is a factor of 20).
MAX_CAP_RESIDUAL: float = 3.0
# Market-capitalization percentiles at which implied slopes are reported (exp. 4).
SLOPE_PERCENTILES: tuple[int, ...] = (10, 25, 50, 75, 90)

# Last calendar day of the period printed above Panel B of Exhibits 4 and 5; the
# text of the paper gives 1994-1999 for the same results.
PRINTED_PANEL_B_END: str = "1995-12-31"

# --- Sensitivity of the unspecified winsorization ---------------------------
# Alternative two-sided tail fractions; not specified in the paper.
WINSOR_SENSITIVITY: tuple[float, ...] = (0.0, 0.001, 0.005, 0.01, 0.025)

# --- Comparison with the paper --------------------------------------------
# Relative differences for the "reproduced" and "not reproduced" verdicts.
REPRODUCED_TOLERANCE: float = 0.10
MATERIAL_TOLERANCE: float = 0.50
# Half a unit in the last printed decimal of the exhibits.
PAPER_ROUNDING: float = 0.00005
