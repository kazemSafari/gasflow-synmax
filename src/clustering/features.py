from __future__ import annotations

from pathlib import Path
from typing import Tuple

import numpy as np
import pandas as pd
from loguru import logger

from utils.formulas import log_transform


def compute_pipeline_daily(df: pd.DataFrame) -> pd.DataFrame:
    """
    Vectorized daily aggregates per pipeline for signed netflow and helpers.

    Requires columns: pipeline_name, eff_gas_day, scheduled_quantity, rec_del_sign
    Provides: signed_quantity (if missing), log_signed_quantity
    """
    base = df.loc[:, ["pipeline_name", "eff_gas_day", "scheduled_quantity", "rec_del_sign"]]
    base = base.dropna(subset=["pipeline_name", "eff_gas_day", "scheduled_quantity", "rec_del_sign"])  # view-friendly
    eff_day = pd.to_datetime(base["eff_gas_day"])  # derived series
    signed = base["scheduled_quantity"] * base["rec_del_sign"]
    tmp = pd.DataFrame({
        "pipeline_name": base["pipeline_name"].values,
        "eff_gas_day": eff_day.values,
        "signed_quantity": signed.values,
    })
    daily = (
        tmp.groupby(["pipeline_name", "eff_gas_day"], as_index=False)["signed_quantity"].sum()
        .sort_values(["pipeline_name", "eff_gas_day"]) 
    )
    daily["log_signed_quantity"] = (
        log_transform(daily["signed_quantity"]).replace([np.inf, -np.inf], np.nan).fillna(0.0)
    )
    return daily


def build_pipeline_profiles(pipeline_daily: pd.DataFrame) -> pd.DataFrame:
    """
    Build per-pipeline feature matrix using log-transformed netflow statistics.

    Features:
      - log_signed_mean
      - log_signed_std
      - signed_volatility (std of raw signed / (abs(mean of raw)+eps))
      - flow_direction_bias (share_pos - share_neg)
      - log_unsigned_total (log of sum(abs(raw)))
    """
    eps = 1e-9

    grp = pipeline_daily.groupby("pipeline_name")
    log_mean = grp["log_signed_quantity"].mean()
    log_std = grp["log_signed_quantity"].std(ddof=0).fillna(0.0)

    raw_sum_abs = grp["signed_quantity"].apply(lambda s: np.abs(s).sum())
    raw_mean = grp["signed_quantity"].mean()
    raw_std = grp["signed_quantity"].std(ddof=0).fillna(0.0)

    # Direction bias
    def bias(series: pd.Series) -> float:
        n = len(series)
        if n == 0:
            return 0.0
        pos = (series > 0).sum()
        neg = (series < 0).sum()
        return float(pos / n - neg / n)

    direction_bias = grp["signed_quantity"].apply(bias)

    features = pd.DataFrame(
        {
            "pipeline_name": log_mean.index,
            "log_signed_mean": log_mean.values,
            "log_signed_std": log_std.values,
            "signed_volatility": (raw_std.values / (np.abs(raw_mean.values) + eps)),
            "flow_direction_bias": direction_bias.values,
            "log_unsigned_total": log_transform(raw_sum_abs.values),
        }
    )

    # Clean up any numerics
    for col in [
        "log_signed_mean",
        "log_signed_std",
        "signed_volatility",
        "flow_direction_bias",
        "log_unsigned_total",
    ]:
        features[col] = (
            pd.to_numeric(features[col], errors="coerce")
            .replace([np.inf, -np.inf], np.nan)
            .fillna(0.0)
        )

    logger.info("Built pipeline_profiles with {} pipelines", len(features))
    return features


