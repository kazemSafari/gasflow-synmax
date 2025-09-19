#!/usr/bin/env python3
"""
Stage 0.5 — Coverage gating
- Temporal filter: eff_gas_day < '2025-08-01'
- Geographic filter: restrict to US states (50 + DC)

Inputs:
- input_parquet: raw parquet (Path)
- output_dir: directory to write gated parquet and metadata

Outputs:
- gated.parquet in output_dir
- gating_metadata.json in output_dir
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, Any

import json
import pandas as pd
from loguru import logger


US_STATE_CODES = {
    "AL","AK","AZ","AR","CA","CO","CT","DE","FL","GA",
    "HI","ID","IL","IN","IA","KS","KY","LA","ME","MD",
    "MA","MI","MN","MS","MO","MT","NE","NV","NH","NJ",
    "NM","NY","NC","ND","OH","OK","OR","PA","RI","SC",
    "SD","TN","TX","UT","VT","VA","WA","WV","WI","WY",
    "DC",
}

STATE_NAME_TO_CODE = {
    "alabama": "AL", "alaska": "AK", "arizona": "AZ", "arkansas": "AR", "california": "CA",
    "colorado": "CO", "connecticut": "CT", "delaware": "DE", "florida": "FL", "georgia": "GA",
    "hawaii": "HI", "idaho": "ID", "illinois": "IL", "indiana": "IN", "iowa": "IA",
    "kansas": "KS", "kentucky": "KY", "louisiana": "LA", "maine": "ME", "maryland": "MD",
    "massachusetts": "MA", "michigan": "MI", "minnesota": "MN", "mississippi": "MS", "missouri": "MO",
    "montana": "MT", "nebraska": "NE", "nevada": "NV", "new hampshire": "NH", "new jersey": "NJ",
    "new mexico": "NM", "new york": "NY", "north carolina": "NC", "north dakota": "ND",
    "ohio": "OH", "oklahoma": "OK", "oregon": "OR", "pennsylvania": "PA", "rhode island": "RI",
    "south carolina": "SC", "south dakota": "SD", "tennessee": "TN", "texas": "TX", "utah": "UT",
    "vermont": "VT", "virginia": "VA", "washington": "WA", "west virginia": "WV", "wisconsin": "WI",
    "wyoming": "WY", "district of columbia": "DC", "dc": "DC"
}


def _find_state_column(df: pd.DataFrame) -> str | None:
    """
    Locate the most likely column holding US state information.

    Searches common variants like 'state_abb', 'STATE', etc.

    Args:
        df: Input DataFrame

    Returns:
        Column name if found, otherwise None
    """
    candidates = [
        "state_abb", "STATE_ABB", "state", "STATE", "State"
    ]
    for c in candidates:
        if c in df.columns:
            return c
    return None


def _normalize_state(df: pd.DataFrame, state_col: str) -> pd.Series:
    """
    Normalize a state column to two-letter uppercase USPS codes.

    If values look like codes already, upper-case them; otherwise map full
    state names to codes. Unknowns become empty strings.

    Args:
        df: DataFrame containing a state column
        state_col: Name of the state column in df

    Returns:
        Pandas Series of normalized state codes
    """
    s = df[state_col]
    # Try to detect if it's already code-like (2 letters)
    s_str = s.astype(str).str.strip()
    is_code_like = s_str.str.fullmatch(r"[A-Za-z]{2}").fillna(False)
    result = s_str.copy()
    if is_code_like.any():
        result = result.str.upper()
    else:
        # Map full names to codes; lower then map
        result = result.str.lower().map(STATE_NAME_TO_CODE).fillna("")
    return result


def run(input_parquet: Path, output_dir: Path) -> Dict[str, Any]:
    """
    Apply temporal and geographic gating to the raw dataset.

    Inputs:
        input_parquet: Path to the source parquet file
        output_dir: Directory where outputs and metadata will be written

    Outputs:
        - gated.parquet: filtered dataset
        - gating_metadata.json: JSON summary of filters and row counts

    Returns:
        Dict with keys:
            rows: int, rows remaining after filters
            dropped: int, rows removed by filters
            output: str, path to gated.parquet
    """
    output_dir.mkdir(parents=True, exist_ok=True)
    logger.info("S0.5 coverage gating | input={} | output_dir={}", input_parquet, output_dir)
    df = pd.read_parquet(input_parquet)

    before_rows = int(len(df))

    # Temporal filter
    if "eff_gas_day" in df.columns:
        df["eff_gas_day"] = pd.to_datetime(df["eff_gas_day"], errors="coerce")
        df = df[df["eff_gas_day"] < pd.Timestamp("2025-08-01")]

    # Geographic filter (US states only)
    state_col = _find_state_column(df)
    kept_states = 0
    if state_col is not None:
        norm_state = _normalize_state(df, state_col)
        mask = norm_state.isin(US_STATE_CODES)
        kept_states = int(mask.sum())
        df = df[mask]

    after_rows = int(len(df))

    out_path = output_dir / "gated.parquet"
    df.to_parquet(out_path, index=False)
    logger.info("S0.5 coverage gating | wrote gated parquet | path={} rows_after={}", out_path, after_rows)

    meta = {
        "input": str(input_parquet),
        "output": str(out_path),
        "rows_before": before_rows,
        "rows_after": after_rows,
        "temporal_cutoff": "eff_gas_day < 2025-08-01",
        "geography": "US states (50 + DC)",
        "state_col_used": state_col,
        "kept_rows_with_valid_state": kept_states if state_col is not None else None,
    }
    (output_dir / "gating_metadata.json").write_text(json.dumps(meta, indent=2))
    logger.info("S0.5 coverage gating | wrote metadata | path={} dropped={}", output_dir / "gating_metadata.json", before_rows - after_rows)

    return {"rows": after_rows, "dropped": before_rows - after_rows, "output": str(out_path)}


