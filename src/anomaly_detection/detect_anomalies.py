#!/usr/bin/env python3
# Minimal anomaly detector for time series:
# - Rolling z-score with re-baseline (point anomalies)
# - Page-Hinkley (level shifts)
# - Ruptures PELT (level shifts)
# - Optional Prophet residual test (forecast-residual anomalies)
#
# Input: CSV with columns: date,value (dates parsable by pandas)
# Usage:
#   python detect_anomalies.py --csv path/to/series.csv --date-col date --value-col value
#   (Or run without args to generate a demo series)

import argparse
import sys
from dataclasses import dataclass
from typing import Optional, Tuple, List

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# Optional imports
try:
    import ruptures as rpt
except Exception:
    rpt = None

try:
    from prophet import Prophet
except Exception:
    Prophet = None


@dataclass
class AnomalyResults:
    df: pd.DataFrame
    roll_flags: pd.Series
    ph_flags: pd.Series
    cp_idx: List[int]
    prophet_flags: Optional[pd.Series] = None


def rolling_zscore(series: pd.Series, window: int = 30, z: float = 3.0, consec: int = 1) -> pd.Series:
    """Trailing-only rolling z-score, no leakage.
    Re-baseline implicitly via rolling window; 'consec' controls strictness.
    Returns boolean Series of anomaly points."""
    mu = series.rolling(window=window, min_periods=window).mean()
    sigma = series.rolling(window=window, min_periods=window).std().replace(0, np.nan)
    zscores = (series - mu) / sigma
    raw = zscores.abs() > z
    if consec <= 1:
        return raw.fillna(False)
    # Require k consecutive breaches to reduce false positives
    consec_hits = raw.astype(int).groupby((~raw).cumsum()).cumsum() >= consec
    return consec_hits.fillna(False)


def page_hinkley(series: pd.Series, delta: float = 0.005, lam: float = 50.0, alpha: float = 0.9999) -> pd.Series:
    """Simple Page-Hinkley test for mean shifts.
    delta: tolerance for normal drift (fraction of std)
    lam: threshold (higher -> fewer detections)
    alpha: forgetting factor for running mean (close to 1 -> slow update)
    Returns boolean Series marking detected shift times."""
    x = series.values.astype(float)
    x = np.nan_to_num(x, nan=np.nanmean(x))
    # normalize by std to roughly scale delta/lam
    s = np.std(x) or 1.0
    delta_abs = delta * s
    mean = x[0]
    m_t = 0.0
    M_t = 0.0
    out = np.zeros_like(x, dtype=bool)
    for t in range(1, len(x)):
        mean = alpha * mean + (1 - alpha) * x[t]
        m_t = m_t + (x[t] - mean - delta_abs)
        M_t = min(M_t, m_t)
        ph = m_t - M_t
        if ph > lam:
            out[t] = True
            # reset after detection
            m_t = 0.0
            M_t = 0.0
    return pd.Series(out, index=series.index)


def ruptures_pelt(series: pd.Series, model: str = "rbf", pen: float = 5e5) -> List[int]:
    """Change-point detection with ruptures PELT.
    Returns list of indices (integer positions, not timestamps) of change boundaries."""
    if rpt is None:
        return []
    x = series.values.reshape(-1, 1)
    algo = rpt.Pelt(model=model).fit(x)
    bkps = algo.predict(pen=pen)  # bkps include the final n as a segment end
    # Return internal boundaries (exclude last endpoint)
    return [b for b in bkps[:-1]]


def prophet_residual_test(df: pd.DataFrame, date_col: str, value_col: str, interval_width: float = 0.95, min_run: int = 3) -> Optional[pd.Series]:
    """Fit Prophet; flag runs of residuals outside prediction interval.
    Returns boolean Series or None if Prophet unavailable."""
    if Prophet is None:
        return None
    m = Prophet(interval_width=interval_width, yearly_seasonality=True, weekly_seasonality=True, daily_seasonality=False)
    train = df[[date_col, value_col]].rename(columns={date_col: "ds", value_col: "y"})
    m.fit(train)
    future = m.make_future_dataframe(periods=0, freq="D")
    fcst = m.predict(future)
    merged = train.merge(fcst[["ds", "yhat", "yhat_lower", "yhat_upper"]], on="ds", how="left")
    outside = (merged["y"] < merged["yhat_lower"]) | (merged["y"] > merged["yhat_upper"])
    # identify sustained runs
    grp = (~outside).cumsum()
    runs = outside.groupby(grp).cumsum()  # increments within each outside run
    sustained = runs >= min_run
    sustained.index = df[date_col]
    sustained.name = "prophet_flag"
    return sustained.reindex(df[date_col])


def demo_series(n: int = 1200, seed: int = 0) -> pd.DataFrame:
    """Generate a demo series with seasonality, two rebound dips, and one level shift down."""
    rng = np.random.default_rng(seed)
    t = np.arange(n)
    seasonal = 5e7 * np.sin(2 * np.pi * t / 365.25) + 2.5e8
    noise = rng.normal(0, 5e6, size=n)
    y = seasonal + noise
    # two sharp dips that rebound
    for idx in [150, 260]:
        y[idx:idx+2] -= 1.8e8
    # one level shift down (persistent drop)
    shift_t = 550
    y[shift_t:] -= 2.6e8
    dates = pd.date_range("2022-01-01", periods=n, freq="D")
    return pd.DataFrame({"date": dates, "value": y})


def run_pipeline(df: pd.DataFrame, date_col: str, value_col: str,
                 z_window: int = 30, z_thresh: float = 3.0, z_consec: int = 1,
                 ph_delta: float = 0.005, ph_lambda: float = 50.0,
                 ruptures_pen: float = 5e5, show: bool = True) -> AnomalyResults:
    df = df[[date_col, value_col]].dropna().sort_values(date_col)
    df.index = pd.to_datetime(df[date_col])
    s = df[value_col].astype(float)

    roll_flags = rolling_zscore(s, window=z_window, z=z_thresh, consec=z_consec)
    ph_flags = page_hinkley(s, delta=ph_delta, lam=ph_lambda)

    cp_idx = ruptures_pelt(s, model="rbf", pen=ruptures_pen)

    prophet_flags = prophet_residual_test(df.reset_index(), date_col=date_col, value_col=value_col, interval_width=0.95, min_run=3)

    # Plot
    fig, ax = plt.subplots(figsize=(12, 5))
    ax.plot(s.index, s.values, label="series", linewidth=1.0)
    ax.plot(s.index, s.rolling(z_window, min_periods=z_window).mean(), label=f"rolling_mean({z_window})", linewidth=1.2)
    # Markers
    ax.scatter(s.index[roll_flags], s[roll_flags], s=12, label="rolling z-score", zorder=3)
    ax.scatter(s.index[ph_flags], s[ph_flags], s=20, marker="v", label="Page-Hinkley", zorder=3)
    if cp_idx:
        ax.vlines(s.index[cp_idx], ymin=s.min(), ymax=s.max(), color="red", linestyles="dashed", label="ruptures CP", alpha=0.6)
    if prophet_flags is not None:
        pf = prophet_flags.reindex(s.index).fillna(False)
        ax.scatter(s.index[pf], s[pf], s=24, marker="x", label="Prophet residual", zorder=3)
    ax.set_title("Anomalies: spikes & level shifts")
    ax.legend()
    ax.grid(True, alpha=0.2)
    fig.tight_layout()
    plt.savefig("/mnt/data/anomalies_plot.png", dpi=150)
    if show:
        plt.show()

    return AnomalyResults(df=df.reset_index(), roll_flags=roll_flags, ph_flags=ph_flags, cp_idx=cp_idx, prophet_flags=prophet_flags)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--csv", type=str, default=None, help="Path to CSV with columns [date,value] (or specify --date-col/--value-col)")
    p.add_argument("--date-col", type=str, default="date")
    p.add_argument("--value-col", type=str, default="value")
    p.add_argument("--no-show", action="store_true", help="Do not display plot (still saves PNG)")
    args = p.parse_args()

    if args.csv:
        df = pd.read_csv(args.csv)
    else:
        print("No CSV provided — generating a demo series with spikes and a level shift...", file=sys.stderr)
        df = demo_series()

    res = run_pipeline(
        df=df,
        date_col=args.date_col,
        value_col=args.value_col,
        show=not args.no_show,
    )

    # Save detections
    out = res.df.copy()
    out["roll_flag"] = res.roll_flags.values
    out["page_hinkley_flag"] = res.ph_flags.values
    if res.prophet_flags is not None:
        pf = res.prophet_flags.reindex(out[args.date_col]).fillna(False).values
    else:
        pf = np.array([False]*len(out))
    out["prophet_flag"] = pf
    # mark ruptures change-points
    out["ruptures_cp"] = False
    for idx in res.cp_idx:
        if 0 <= idx < len(out):
            out.loc[idx, "ruptures_cp"] = True
    out_path = "/mnt/data/anomaly_detections.csv"
    out.to_csv(out_path, index=False)
    print(f"Saved detections to {out_path}")
    print("Plot saved to /mnt/data/anomalies_plot.png")
    print("Tip: install Kats for Meta's built-in change-point detectors (kats.detectors.cusum / bocpd).")

if __name__ == "__main__":
    main()
