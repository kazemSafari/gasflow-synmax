#!/usr/bin/env python3
"""
Stage 2 — Pre-ER missing-data handling for non-ER keys.
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, Any

import pandas as pd
from loguru import logger


ER_KEYS = {"pipeline_name", "loc_name", "connecting_pipeline", "connecting_entity", "eff_gas_day", "rec_del_sign"}


def run(input_parquet: Path, output_dir: Path) -> Dict[str, Any]:
    """
    Impute missing values for non-ER columns and add *_imputed_pre_er flags.

    Inputs:
        input_parquet: Path to the parquet produced by S1
        output_dir: Directory to write with_flags.parquet

    Output:
        - with_flags.parquet: dataset with imputed values and boolean flags

    Returns:
        Dict with keys:
            rows: int, row count after processing
            imputed_cols: list[str], columns that were imputed
            output: str, path to with_flags.parquet
    """
    output_dir.mkdir(parents=True, exist_ok=True)
    logger.info("S2 missing-data | input={} | output_dir={}", input_parquet, output_dir)
    df = pd.read_parquet(input_parquet)

    imputed_cols = []

    for col in df.columns:
        if col in ER_KEYS:
            continue
        if pd.api.types.is_numeric_dtype(df[col]):
            median = df[col].median(skipna=True)
            mask = df[col].isna()
            if mask.any():
                df[f"{col}_imputed_pre_er"] = False
                df.loc[mask, col] = median
                df.loc[mask, f"{col}_imputed_pre_er"] = True
                imputed_cols.append(col)
        elif df[col].dtype == object:
            # add Unknown class for missing strings
            mask = df[col].isna()
            if mask.any():
                df[f"{col}_imputed_pre_er"] = False
                df.loc[mask, col] = "Unknown"
                df.loc[mask, f"{col}_imputed_pre_er"] = True
                imputed_cols.append(col)

    out_path = output_dir / "with_flags.parquet"
    df.to_parquet(out_path, index=False)
    logger.info("S2 missing-data | wrote imputed parquet | path={} rows={} imputed_cols_count={}", out_path, int(len(df)), len(imputed_cols))

    return {"rows": int(len(df)), "imputed_cols": imputed_cols, "output": str(out_path)}


