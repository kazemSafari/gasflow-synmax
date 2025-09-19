#!/usr/bin/env python3
"""
Stage 1 — Raw hygiene: enforce types, normalize text keys, drop exact duplicates.
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, Any, List

import pandas as pd
from loguru import logger


TEXT_COLS: List[str] = [
    "pipeline_name",
    "loc_name",
    "connecting_pipeline",
    "connecting_entity",
]


def _normalize_text_series(s: pd.Series) -> pd.Series:
    """
    Normalize text values for robust ER matching.

    Operations:
    - Unicode normalization (NFKC)
    - Trim and collapse internal whitespace
    - Case-fold to normalize case differences

    Args:
        s: Input pandas Series

    Returns:
        Series with normalized text values (non-object dtypes returned unchanged)
    """
    if s.dtype == object:
        return (
            s.astype(str)
            .str.normalize("NFKC")
            .str.strip()
            .str.replace(r"\s+", " ", regex=True)
            .str.casefold()
        )
    return s


def run(input_parquet: Path, output_dir: Path) -> Dict[str, Any]:
    """
    Enforce types, normalize ER text keys, and drop exact duplicates.

    Inputs:
        input_parquet: Path to the parquet produced by S0.5
        output_dir: Directory to write normalized.parquet

    Output:
        - normalized.parquet: cleaned dataset with normalized text keys

    Returns:
        Dict with keys:
            rows: int, rows after deduplication
            dropped: int, duplicates removed
            output: str, path to normalized.parquet
    """
    output_dir.mkdir(parents=True, exist_ok=True)
    logger.info("S1 hygiene | input={} | output_dir={}", input_parquet, output_dir)
    df = pd.read_parquet(input_parquet)

    # Enforce types
    if "eff_gas_day" in df.columns:
        df["eff_gas_day"] = pd.to_datetime(df["eff_gas_day"], errors="coerce")
    if "rec_del_sign" in df.columns:
        df["rec_del_sign"] = pd.to_numeric(df["rec_del_sign"], errors="coerce").astype("Int64").astype("float").astype("int", errors="ignore")
    if "scheduled_quantity" in df.columns:
        df["scheduled_quantity"] = pd.to_numeric(df["scheduled_quantity"], errors="coerce")

    # Normalize text columns (ER keys)
    for col in TEXT_COLS:
        if col in df.columns:
            df[col] = _normalize_text_series(df[col])

    # Drop exact duplicates
    before = len(df)
    df = df.drop_duplicates()
    after = len(df)

    out_path = output_dir / "normalized.parquet"
    df.to_parquet(out_path, index=False)
    logger.info("S1 hygiene | wrote normalized parquet | path={} rows_after={} duplicates_removed={}", out_path, int(after), int(before - after))

    return {"rows": int(after), "dropped": int(before - after), "output": str(out_path)}


