#!/usr/bin/env python3
"""
Canonical Dataset Preprocessing Pipeline

🎯 Purpose: Build and validate the authoritative post-ER dataset ONCE in a dedicated location.
This dataset is used by all downstream analysis modules.

📊 Complete Data Flow:
    Raw Data (23.8M rows)
        ↓ S0.5: Temporal + Geographic Filtering
    Gated Data (22.8M rows) 
        ↓ S1: Text Normalization + Deduplication  
    Clean Data (22.4M rows)
        ↓ S2: Missing Data Imputation (non-ER columns)
    Imputed Data (22.4M rows + flags)
        ↓ S3: Entity Resolution (fuzzy + semantic matching)
    Entity Lookup CSV (19,483 canonical entities)
        ↓ S4: Apply ER Canonical Columns
    Final Dataset (22.4M rows × 34 columns)
        ↓ Copy to data_transformed/
    Canonical Dataset Ready! ✅

🔧 Pipeline Stages (S0.5→S1→S2→S3→S4):
- S0.5: Coverage gating: temporal/geographic filters
- S1: Text normalization and deduplication  
- S2: Missing data handling (non-ER columns only)
- S3: Entity resolution (fuzzy + semantic matching)
- S4: Apply ER canonical columns

🏗️ Architecture Patterns:
- Lazy Execution: Only runs if dataset missing/invalid
- Modular Stages: Each stage is independent with clear inputs/outputs  
- Auto Cleanup: Temporary files removed after completion
- Rich Logging: Detailed loguru logging throughout
- Validation: Comprehensive dataset validation before/after
- Data Preservation: ER key columns untouched until stage S4
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, Any, List
import pandas as pd
import polars as pl
from loguru import logger
import matplotlib.pyplot as plt
from pathlib import Path as _PathAlias
from src.utils.paths import data_transformed_dir, get_canonical_data_file

# Plotly is optional; fall back to Matplotlib/HTML if image export unavailable
try:
    import plotly.graph_objects as go
    _HAVE_PLOTLY = True
except Exception:
    _HAVE_PLOTLY = False


def main() -> Path:
    """
    🚀 Main preprocessing pipeline entry point.
    
    Ensures canonical post-ER dataset exists using lazy execution pattern:
    1. Check if `data_transformed/canonical_dataset.parquet` exists
    2. If exists → Validate ER columns and data quality
    3. If valid → Use existing dataset ✅ (skip pipeline)
    4. If missing/invalid → Run full S0.5→S1→S2→S3→S4 pipeline
    
    📥 Input: 
        - Raw data: `data/pipeline_data.parquet` (23.8M rows)
        - ER config: `config/entity_resolution.json`
        
    📤 Output:
        - Canonical dataset: `data_transformed/canonical_dataset.parquet` (22.4M rows × 34 cols)
        - ER diagnostics: `data_transformed/diagnostics/` (CSV + PNGs)
        - Intermediate temps: `results/preprocessing/temp/` (auto-cleaned)
        
    🔧 Pipeline Stages:
        - S0.5: Coverage gating (temporal + geographic filters) → 22.8M rows
        - S1: Text normalization + deduplication → 22.4M rows (401K duplicates removed)
        - S2: Missing data imputation (non-ER columns) + flags → 22.4M + imputation flags
        - S3: Entity resolution (fuzzy + semantic) → 19,483 canonical entities (10.5% reduction)
        - S4: Apply ER canonical columns → 22.4M rows × 34 columns with 100% ER coverage
        
    ⏱️ Performance: Full pipeline ~10-15 minutes, validation only ~seconds
    
    Returns:
        Path: Path to canonical dataset parquet file
        
    Raises:
        RuntimeError: If raw data missing, preprocessing fails, or validation fails
        
    Example:
        >>> from src.preprocessing.canonical_dataset import main
        >>> canonical_path = main()
        >>> print(f"Dataset ready: {canonical_path}")
    """
    canonical_path = data_transformed_dir() / "canonical_dataset.parquet"
    
    if canonical_path.exists():
        logger.info("Found existing canonical dataset: {}", canonical_path)
        if _validate_canonical_dataset(canonical_path):
            logger.info("Validation passed - using existing dataset")
            return canonical_path
        else:
            logger.warning("Validation failed - rebuilding dataset")
    else:
        logger.info("No canonical dataset found at: {}", canonical_path)
        logger.info("Starting preprocessing pipeline…")
    
    # Run preprocessing pipeline
    _run_preprocessing_pipeline(canonical_path)
    
    # Final validation
    if not _validate_canonical_dataset(canonical_path):
        raise RuntimeError("Preprocessing completed but validation failed")
    
    logger.info("Canonical dataset ready")
    return canonical_path


def _validate_canonical_dataset(path: Path) -> bool:
    """
    🔍 Validates the canonical dataset structure and ER column coverage.
    
    Comprehensive validation checks:
    1. Dataset exists and is readable
    2. Non-empty dataset (>0 rows)
    3. Required ER columns present:
       - `er_pipeline_name_canonical`
       - `er_connecting_pipeline_canonical` 
       - `er_connecting_entity_canonical`
       - `er_loc_name_canonical`
       - `entity_name_canonical` (primary entity)
       - `entity_id` (primary stable hash)
    4. ER column coverage >80% (non-null values)
    5. Original ER key columns preserved:
       - `pipeline_name`, `connecting_pipeline`, `connecting_entity`, `loc_name`
    
    ⚡ Performance: Uses polars for fast validation (~seconds for 22.4M rows)
    
    Args:
        path: Path to canonical dataset parquet file
        
    Returns:
        bool: True if all validation checks pass, False otherwise
        
    Side Effects:
        - Logs validation progress and results via loguru
        - Reports dataset shape (rows × cols)  
        - Reports ER column coverage percentages
        
    Example:
        >>> canonical_path = Path("data_transformed/canonical_dataset.parquet")
        >>> is_valid = _validate_canonical_dataset(canonical_path)
        >>> # Logs: "Dataset shape: 22,400,123 rows × 34 cols"
        >>> # Logs: "entity_name_canonical: 100.0% coverage"
    """
    try:
        # Use polars for fast validation
        df = pl.read_parquet(path)
        
        # Check basic structure
        if df.height == 0:
            logger.error("Validation: Dataset is empty")
            return False
            
        logger.info("Dataset shape: {rows:,} rows × {cols}", rows=df.height, cols=df.width)
        
        # Check required ER columns exist
        required_er_columns = [
            "er_pipeline_name_canonical",
            "er_connecting_pipeline_canonical", 
            "er_connecting_entity_canonical",
            "er_loc_name_canonical",
            "entity_name_canonical",  # Primary entity
            "entity_id"               # Primary ID
        ]
        
        missing_columns = []
        for col in required_er_columns:
            if col not in df.columns:
                missing_columns.append(col)
        
        if missing_columns:
            logger.error("Validation: Missing ER columns: {}", missing_columns)
            return False
            
        logger.info("All required ER columns present")
        
        # Check ER columns have reasonable coverage (>80% non-null)
        coverage_issues = []
        for col in required_er_columns:
            non_null_count = df.select(pl.col(col).is_not_null().sum()).item()
            coverage_pct = (non_null_count / df.height) * 100
            
            if coverage_pct < 80.0:
                coverage_issues.append(f"{col}: {coverage_pct:.1f}%")
            else:
                logger.info("{}: {:.1f}% coverage", col, coverage_pct)
        
        if coverage_issues:
            logger.error("Validation: Low ER column coverage: {}", coverage_issues)
            return False
            
        # Check original ER key columns exist
        er_key_columns = ["pipeline_name", "connecting_pipeline", "connecting_entity", "loc_name"]
        missing_keys = [col for col in er_key_columns if col not in df.columns]
        if missing_keys:
            logger.error("Validation: Missing original ER key columns: {}", missing_keys)
            return False
        
        logger.info("All original ER key columns present")
        logger.info("Dataset validation passed")
        return True
        
    except Exception as e:
        logger.exception("Validation error: {}", e)
        return False


def _run_preprocessing_pipeline(output_path: Path) -> None:
    """
    🔄 Orchestrates the complete 5-stage preprocessing pipeline.
    
    Runs all pipeline stages sequentially with comprehensive error handling:
    
    📋 Pipeline Stages (S0.5→S1→S2→S3→S4):
    - **S0.5 Coverage Gating**: Apply temporal (`eff_gas_day < '2025-08-01'`) and geographic (US states only) filters
      🎯 Input: `data/pipeline_data.parquet` (23.8M rows) → Output: `temp/S0_5_gating/gated.parquet` (22.8M rows)
      
    - **S1 Text Hygiene**: Normalize ER key columns (Unicode NFKC, trim, case folding) + remove exact duplicates  
      🎯 Input: 22.8M rows → Output: `temp/S1_hygiene/normalized.parquet` (22.4M rows, 401K duplicates removed)
      
    - **S2 Missing Data**: Conservative imputation for non-ER columns (median for numeric, "Unknown" for text) + add flags
      🎯 Input: 22.4M rows → Output: `temp/S2_imputed_nonkeys/with_flags.parquet` (22.4M + imputation flags)
      ⚠️  Preserves ER key columns untouched for entity resolution
      
    - **S3 Entity Resolution**: Multi-stage fuzzy + semantic matching using OptimizedEntityResolver
      🎯 Input: 22.4M rows → Output: `results/preprocessing/S3_entity_resolution/unified_entity_lookup.csv`
      📊 Entities: 21,777 → 19,483 (10.5% reduction) across 4 ER columns
      
    - **S4 Apply ER**: Attach canonical columns using entity lookup table  
      🎯 Input: Imputed data + Entity lookup → Output: `temp/S4_post_er/with_er.parquet` (22.4M × 34 cols)
      ✅ Adds: `er_*_canonical`, `entity_name_canonical`, `entity_id`, `er_confidence`, `er_status`
    
    🧹 Architecture:
    - **Temp Directory**: Creates `results/preprocessing/temp/` for intermediate files (auto-cleaned)
    - **Error Handling**: Validates each stage output exists before proceeding
    - **Rich Logging**: Detailed stage timing and row/column counts via loguru
    - **Final Copy**: Copies S4 result to final `data_transformed/canonical_dataset.parquet`
    - **Diagnostics**: Generates ER reduction analysis plots and mapping samples
    
    ⏱️ Performance: ~10-15 minutes for full pipeline, stages run sequentially
    
    Args:
        output_path: Final destination path for canonical dataset parquet
        
    Raises:
        RuntimeError: If raw data missing, any stage fails, or outputs not found
        
    Side Effects:
        - Creates and cleans up temporary directory `results/preprocessing/temp/`
        - Saves ER diagnostics to `{output_path.parent}/diagnostics/`
        - Comprehensive loguru logging of progress and statistics
        
    Example:
        >>> output_path = Path("data_transformed/canonical_dataset.parquet") 
        >>> _run_preprocessing_pipeline(output_path)
        >>> # Logs: "S0.5 completed | output=temp/S0_5_gating/gated.parquet"
        >>> # Logs: "Preprocessing pipeline completed | final_artifact=data_transformed/canonical_dataset.parquet"
    """
    from pathlib import Path
    
    # Ensure output directory exists
    output_path.parent.mkdir(parents=True, exist_ok=True)
    
    # Create temporary working directory
    temp_dir = Path("results/preprocessing/temp")
    temp_dir.mkdir(parents=True, exist_ok=True)
    
    try:
        # Step 1: S0.5 Coverage gating
        logger.info("S0.5 coverage gating: apply temporal/geographic filters")
        raw_data = Path("data/pipeline_data.parquet")
        if not raw_data.exists():
            raise RuntimeError(f"Raw data not found: {raw_data}")
        
        gated_path = _run_s05_gating(raw_data, temp_dir)
        logger.info("S0.5 completed | output={}", gated_path)
        
        # Step 2: S1 Text normalization
        logger.info("S1 hygiene: normalize ER text keys and deduplicate")
        normalized_path = _run_s1_hygiene(gated_path, temp_dir)
        logger.info("S1 completed | output={}", normalized_path)
        
        # Step 3: S2 Missing data handling (non-ER columns only)
        logger.info("S2 missing-data: impute non-ER columns and add flags")
        imputed_path = _run_s2_missing(normalized_path, temp_dir)
        logger.info("S2 completed | output={}", imputed_path)
        
        # Step 4: S3 Entity resolution
        logger.info("S3 entity resolution: build canonical entity mappings")
        er_lookup_path = _run_s3_entity_resolution(imputed_path, temp_dir)
        logger.info("S3 completed | lookup={}", er_lookup_path)
        
        # Step 5: S4 Apply ER canonical columns
        logger.info("S4 post-ER: apply canonical columns to dataset")
        final_path = _run_s4_apply_er(imputed_path, er_lookup_path, temp_dir)
        logger.info("S4 completed | output={}", final_path)
        
        # Step 6: Diagnostics + visualizations (ER coverage & reductions)
        try:
            _generate_er_diagnostics_and_plots(
                pre_er_path=imputed_path,
                post_er_path=final_path,
                report_root=output_path.parent,
            )
        except Exception as viz_err:
            logger.warning("Diagnostics/visualizations failed: {}", viz_err)

        # Copy final result
        import shutil
        shutil.copy2(final_path, output_path)
        logger.info("Preprocessing pipeline completed | final_artifact={}", output_path)
        
    except Exception as e:
        logger.exception("Preprocessing failed: {}", e)
        raise
    finally:
        # Clean up temporary directory
        import shutil
        if temp_dir.exists():
            shutil.rmtree(temp_dir, ignore_errors=True)


def _run_s05_gating(input_parquet: Path, temp_dir: Path) -> Path:
    """
    🚪 Stage S0.5: Coverage gating with temporal and geographic filters.
    
    Applies data quality filters to ensure sufficient coverage for analysis:
    
    🔧 Filtering Logic:
    - **Temporal Filter**: Remove records where `eff_gas_day >= '2025-08-01'` (future dates)
    - **Geographic Filter**: Keep only US states (50 states + DC), normalize state names
    - **Purpose**: Ensure temporal consistency and geographic focus for pipeline analysis
    
    📊 Expected Impact: 23.8M → 22.8M rows (~1M future/invalid records removed)
    
    🎯 Implementation:
    - Uses `src/preprocessing/stages/s0_5_gating.py`
    - State normalization: handles abbreviations, full names, case variations
    - Preserves all columns, only filters rows
    
    Args:
        input_parquet: Raw pipeline data file (`data/pipeline_data.parquet`)
        temp_dir: Temporary directory for intermediate files
        
    Returns:
        Path: Path to gated parquet file (`temp/S0_5_gating/gated.parquet`)
        
    Raises:
        RuntimeError: If S0.5 stage fails or output file not created
        
    Side Effects:
        - Creates `temp/S0_5_gating/` directory
        - Logs input→output path and row counts (before/after/dropped)
        
    Example:
        >>> raw_data = Path("data/pipeline_data.parquet")
        >>> temp_dir = Path("results/preprocessing/temp") 
        >>> gated_path = _run_s05_gating(raw_data, temp_dir)
        >>> # Logs: "S0.5 coverage gating | input=data/pipeline_data.parquet -> output=temp/S0_5_gating/gated.parquet | rows_after=22,800,000 dropped=1,000,000"
    """
    # Import the existing S0.5 gating logic
    from src.preprocessing.stages.s0_5_gating import run as s05_run
    
    s05_dir = temp_dir / "S0_5_gating"
    result = s05_run(input_parquet, s05_dir)
    
    gated_path = Path(result["output"])
    if not gated_path.exists():
        raise RuntimeError(f"S0.5 gating failed - output not found: {gated_path}")
    
    rows_after = result["rows"]
    rows_dropped = result["dropped"] 
    logger.info("S0.5 coverage gating | input={} -> output={} | rows_after={} dropped={}", input_parquet, gated_path, rows_after, rows_dropped)
    
    return gated_path


def _run_s1_hygiene(input_parquet: Path, temp_dir: Path) -> Path:
    """
    🧹 Stage S1: Text hygiene and deduplication for ER key preparation.
    
    Normalizes ER key columns and removes exact duplicate rows:
    
    🔧 Text Normalization (ER Keys Only):
    - **Columns**: `pipeline_name`, `loc_name`, `connecting_pipeline`, `connecting_entity`
    - **Unicode Normalization**: NFKC form (canonical composition)
    - **Whitespace**: Strip leading/trailing whitespace
    - **Case Folding**: Lowercase conversion for consistent matching
    - **Purpose**: Prepare clean ER keys for optimal entity resolution performance
    
    ♻️ Deduplication:
    - **Method**: Remove exact duplicate rows (all columns identical)
    - **Preserves**: First occurrence of each unique row combination
    - **Impact**: Reduces dataset size and improves processing efficiency
    
    📊 Expected Impact: 22.8M → 22.4M rows (~401K duplicates removed, ~1.7% reduction)
    
    🎯 Implementation:
    - Uses `src/preprocessing/stages/s1_hygiene.py`
    - Non-ER columns preserved unchanged
    - Maintains original column order and data types
    
    Args:
        input_parquet: Gated data file from S0.5 (`temp/S0_5_gating/gated.parquet`)
        temp_dir: Temporary directory for intermediate files
        
    Returns:
        Path: Path to normalized parquet file (`temp/S1_hygiene/normalized.parquet`)
        
    Raises:
        RuntimeError: If S1 stage fails or output file not created
        
    Side Effects:
        - Creates `temp/S1_hygiene/` directory
        - Logs input→output path, row counts, and duplicates removed
        
    Example:
        >>> gated_data = Path("temp/S0_5_gating/gated.parquet")
        >>> temp_dir = Path("results/preprocessing/temp")
        >>> normalized_path = _run_s1_hygiene(gated_data, temp_dir)
        >>> # Logs: "S1 hygiene | input=temp/S0_5_gating/gated.parquet -> output=temp/S1_hygiene/normalized.parquet | rows_after=22,400,000 duplicates_removed=401,000"
    """
    # Import the existing S1 hygiene logic
    from src.preprocessing.stages.s1_hygiene import run as s1_run
    
    s1_dir = temp_dir / "S1_hygiene"
    result = s1_run(input_parquet, s1_dir)
    
    normalized_path = Path(result["output"])
    if not normalized_path.exists():
        raise RuntimeError(f"S1 hygiene failed - output not found: {normalized_path}")
    
    rows_after = result["rows"]
    rows_dropped = result["dropped"]
    logger.info("S1 hygiene | input={} -> output={} | rows_after={} duplicates_removed={}", input_parquet, normalized_path, rows_after, rows_dropped)
    
    return normalized_path


def _run_s2_missing(input_parquet: Path, temp_dir: Path) -> Path:
    """
    🔧 Stage S2: Conservative missing data imputation (non-ER columns only).
    
    Handles missing values using conservative imputation while preserving ER keys:
    
    🚫 ER Keys (Preserved Untouched):
    - **Columns**: `pipeline_name`, `loc_name`, `connecting_pipeline`, `connecting_entity`, `eff_gas_day`, `rec_del_sign`
    - **Reason**: Entity resolution algorithms need original raw text for optimal fuzzy/semantic matching
    - **Strategy**: Leave missing values as-is for ER processing in S3
    
    ✅ Non-ER Columns (Imputed):
    - **Numeric Columns**: Fill missing with median value (robust to outliers)
    - **Text/Categorical Columns**: Fill missing with "Unknown" placeholder
    - **Tracking**: Add `*_imputed_pre_er` boolean flag columns to track imputed values
    - **Purpose**: Ensure downstream analysis has complete data while preserving auditability
    
    📊 Expected Impact: 22.4M rows maintained, additional imputation flag columns added
    
    🎯 Implementation:
    - Uses `src/preprocessing/stages/s2_missing.py`
    - Conservative strategy: median for numeric (not mean) to avoid outlier influence
    - Explicit tracking: every imputed column gets corresponding boolean flag
    - Data types preserved: numeric→numeric, object→object
    
    Args:
        input_parquet: Normalized data file from S1 (`temp/S1_hygiene/normalized.parquet`)
        temp_dir: Temporary directory for intermediate files
        
    Returns:
        Path: Path to imputed parquet file (`temp/S2_imputed_nonkeys/with_flags.parquet`)
        
    Raises:
        RuntimeError: If S2 stage fails or output file not created
        
    Side Effects:
        - Creates `temp/S2_imputed_nonkeys/` directory
        - Logs input→output path, row count, and imputed column count
        - Logs sample of imputed column names (first 5) for verification
        
    Example:
        >>> normalized_data = Path("temp/S1_hygiene/normalized.parquet")
        >>> temp_dir = Path("results/preprocessing/temp")
        >>> imputed_path = _run_s2_missing(normalized_data, temp_dir)
        >>> # Logs: "S2 missing-data | input=temp/S1_hygiene/normalized.parquet -> output=temp/S2_imputed_nonkeys/with_flags.parquet | rows=22,400,000 imputed_cols_count=8"
        >>> # Logs: "S2 missing-data | imputed_columns_sample=netflow_mscf, capacity_mscf, pressure_psig, temperature_f, ..."
    """
    # Import the existing S2 missing data logic
    from src.preprocessing.stages.s2_missing import run as s2_run
    
    s2_dir = temp_dir / "S2_imputed_nonkeys"
    result = s2_run(input_parquet, s2_dir)
    
    imputed_path = Path(result["output"])
    if not imputed_path.exists():
        raise RuntimeError(f"S2 missing data handling failed - output not found: {imputed_path}")
    
    rows_after = result["rows"]
    imputed_cols = result["imputed_cols"]
    logger.info("S2 missing-data | input={} -> output={} | rows={} imputed_cols_count={}", input_parquet, imputed_path, rows_after, len(imputed_cols))
    if imputed_cols:
        logger.info("S2 missing-data | imputed_columns_sample={}", ", ".join(imputed_cols[:5]) + ("..." if len(imputed_cols) > 5 else ""))
    
    return imputed_path


def _run_s3_entity_resolution(input_parquet: Path, temp_dir: Path) -> Path:
    """
    🏷️ Stage S3: Multi-stage entity resolution with fuzzy and semantic matching.
    
    Creates canonical entity mappings using sophisticated matching algorithms:
    
    🎯 Target ER Columns:
    - **`pipeline_name`**: Natural gas pipeline company names
    - **`connecting_pipeline`**: Interconnected pipeline references  
    - **`connecting_entity`**: Connected entity/company names
    - **`loc_name`**: Location/facility names
    
    🔬 Multi-Stage Matching Process:
    1. **Exact Matching**: Perfect string matches after normalization
    2. **Fuzzy Matching**: RapidFuzz with 92% similarity threshold, multiprocessing enabled
    3. **Semantic Matching**: spaCy NLP for contextual similarity (energy domain)
    4. **Cross-Column Matching**: Link entities across different column types (pipeline ↔ connecting_pipeline)
    
    📊 Expected Entity Reduction: 21,777 → 19,483 entities (10.5% reduction across all ER columns)
    
    🎯 Implementation:
    - **Engine**: `OptimizedEntityResolver` from `src/entity_recognition/core/optimized_entity_resolver.py`
    - **Config**: `config/entity_resolution.json` (thresholds, matching rules)
    - **Performance**: Multiprocessing for fuzzy matching, ~5-8 minutes processing time
    - **Output Format**: CSV lookup table mapping original → canonical entities
    
    🗂️ Output Structure (`unified_entity_lookup.csv`):
    - **Columns**: `column`, `original`, `canonical`
    - **Format**: One row per unique original→canonical mapping
    - **Usage**: Applied in S4 to add canonical columns to dataset
    
    Args:
        input_parquet: Imputed data file from S2 (`temp/S2_imputed_nonkeys/with_flags.parquet`)
        temp_dir: Temporary directory (unused - S3 outputs go to stable location)
        
    Returns:
        Path: Path to entity lookup CSV (`results/preprocessing/S3_entity_resolution/unified_entity_lookup.csv`)
        
    Raises:
        RuntimeError: If ER config missing, entity resolution fails, or lookup file not created
        
    Side Effects:
        - Creates `results/preprocessing/S3_entity_resolution/` directory (persistent, not temp)
        - Saves intermediate ER artifacts (statistics, mappings) for debugging
        - Logs total entities resolved and per-column statistics
        - Performance timing logged for optimization monitoring
        
    Example:
        >>> imputed_data = Path("temp/S2_imputed_nonkeys/with_flags.parquet")
        >>> temp_dir = Path("results/preprocessing/temp")
        >>> lookup_path = _run_s3_entity_resolution(imputed_data, temp_dir)
        >>> # Logs: "S3 entity resolution | input=temp/S2_imputed_nonkeys/with_flags.parquet -> lookup=results/preprocessing/S3_entity_resolution/unified_entity_lookup.csv | entities_total=19483"
        >>> # Logs: "S3 entity resolution | pipeline_name: 8942 canonical entities"
    """
    # Import the existing entity recognition system
    from src.entity_recognition.core.optimized_entity_resolver import OptimizedEntityResolver
    from src.utils.paths import results_dir
    
    # Use existing ER configuration
    project_root = Path(__file__).parent.parent.parent
    config_file = project_root / "config" / "entity_resolution.json"
    
    if not config_file.exists():
        raise RuntimeError(f"Entity resolution config not found: {config_file}")
    
    # Persist S3 outputs in a stable, non-temp location under results/
    s3_dir = results_dir() / "preprocessing" / "S3_entity_resolution"
    s3_dir.mkdir(parents=True, exist_ok=True)
    
    resolver = OptimizedEntityResolver(str(config_file))
    results = resolver.run_complete_workflow(str(input_parquet), str(s3_dir))
    
    if not results.get("success"):
        raise RuntimeError(f"Entity resolution failed: {results.get('error', 'unknown error')}")
    
    # Find the unified lookup file
    lookup_path = s3_dir / "unified_entity_lookup.csv"
    if not lookup_path.exists():
        raise RuntimeError(f"Entity resolution lookup not found: {lookup_path}")
    
    # Get ER stats for reporting
    er_results = results.get("results", {})
    total_entities = sum(len(er_results.get(col, {})) for col in ["pipeline_name", "connecting_pipeline", "connecting_entity", "loc_name"])
    logger.info("S3 entity resolution | input={} -> lookup={} | entities_total={}", input_parquet, lookup_path, total_entities)
    
    # Report per-column stats if available
    for col in ["pipeline_name", "connecting_pipeline", "connecting_entity", "loc_name"]:
        if col in er_results:
            col_entities = len(er_results[col])
            logger.info("S3 entity resolution | {}: {} canonical entities", col, col_entities)
    
    return lookup_path


def _run_s4_apply_er(input_parquet: Path, lookup_csv: Path, temp_dir: Path) -> Path:
    """
    📋 Stage S4: Apply entity resolution canonical columns to dataset.
    
    Attaches canonical ER columns using the lookup table from S3:
    
    📊 Added ER Columns (Per-Column Canonicals):
    - **`er_pipeline_name_canonical`**: Canonical pipeline company name
    - **`er_connecting_pipeline_canonical`**: Canonical connecting pipeline name  
    - **`er_connecting_entity_canonical`**: Canonical entity/company name
    - **`er_loc_name_canonical`**: Canonical location/facility name
    - **`er_*_entity_id`**: Stable SHA-1 hash IDs (16 chars) for each canonical entity
    - **`er_*_confidence`**: Matching confidence scores (1.0=exact, 0.95=normalized, 0.80=fuzzy, <0.80=low)
    
    🎯 Primary Entity Columns (Dataset-Level):
    - **`entity_name_canonical`**: Primary entity name (defaults to connecting_entity, fallback to pipeline_name)
    - **`entity_id`**: Primary stable entity ID (SHA-1 hash of canonical name)
    - **`er_confidence`**: Overall entity resolution confidence score
    - **`er_status`**: Categorical status ("exact", "normalized", "fuzzy", "low", "unknown")
    
    🔗 Lookup Logic:
    - **Mapped Values**: Use canonical from lookup table + calculated confidence
    - **Unmapped Values**: Pass-through original value with 1.0 confidence (exact match)
    - **Missing Values**: Preserve as-is with unknown confidence
    
    📊 Expected Output: 22.4M rows × 34 columns (original 25 + 9 ER columns)
    
    🎯 Implementation:
    - **Engine**: `apply_er()` from `src/entity_recognition/apply_er.py`
    - **Method**: Pandas map() operations for efficient lookup joins
    - **ID Generation**: Stable SHA-1 hashing ensures consistent entity IDs across runs
    - **Confidence Scoring**: RapidFuzz similarity scores from S3 matching process
    
    Args:
        input_parquet: Imputed data file from S2 (`temp/S2_imputed_nonkeys/with_flags.parquet`)
        lookup_csv: Entity lookup table from S3 (`results/preprocessing/S3_entity_resolution/unified_entity_lookup.csv`)
        temp_dir: Temporary directory for intermediate files
        
    Returns:
        Path: Path to final ER-enhanced dataset (`temp/S4_post_er/with_er.parquet`)
        
    Raises:
        RuntimeError: If S4 application fails or output file not created
        
    Side Effects:
        - Creates `temp/S4_post_er/` directory
        - Logs input paths, output path, final row and column counts
        - Preserves original column order, appends ER columns at end
        
    Example:
        >>> imputed_data = Path("temp/S2_imputed_nonkeys/with_flags.parquet")
        >>> lookup_csv = Path("results/preprocessing/S3_entity_resolution/unified_entity_lookup.csv")
        >>> temp_dir = Path("results/preprocessing/temp")
        >>> final_path = _run_s4_apply_er(imputed_data, lookup_csv, temp_dir)
        >>> # Logs: "S4 apply-ER | input=temp/S2_imputed_nonkeys/with_flags.parquet lookup=results/preprocessing/S3_entity_resolution/unified_entity_lookup.csv -> output=temp/S4_post_er/with_er.parquet | rows=22,400,000 cols=34"
    """
    # Import the existing ER application logic
    from src.entity_recognition.apply_er import apply_er
    
    s4_dir = temp_dir / "S4_post_er"
    s4_dir.mkdir(parents=True, exist_ok=True)
    
    output_path = s4_dir / "with_er.parquet"
    result = apply_er(input_parquet, lookup_csv, output_path)
    
    if not Path(result["output"]).exists():
        raise RuntimeError(f"S4 ER application failed - output not found: {result['output']}")
    
    rows = result["rows"]
    cols = result["cols"] 
    logger.info("S4 apply-ER | input={} lookup={} -> output={} | rows={} cols={}", input_parquet, lookup_csv, result["output"], rows, cols)
    
    return Path(result["output"])


def _generate_er_diagnostics_and_plots(pre_er_path: Path, post_er_path: Path, report_root: Path) -> None:
    """
    📊 Generate comprehensive ER diagnostics, visualizations, and mapping samples.
    
    Creates detailed analysis of entity resolution impact on data quality:
    
    📋 Generated Artifacts:
    1. **`er_key_columns_diagnostics.csv`**: Quantitative ER statistics per column
       - Columns: `column`, `rows_non_null`, `unique_raw`, `canonical_entities`, `reduction_unique_to_entities_pct`
       - Metrics: Row counts, unique value counts, entity reduction percentages
       
    2. **`er_reduction_grouped_bars.png`**: Visual comparison chart (log-scale)
       - Series: Rows (non-null) vs Unique (raw) vs Entities (canonical)
       - Format: Grouped bar chart with log y-axis for readability
       - Fallback: HTML export if PNG unavailable, Matplotlib if Plotly fails
       
    3. **`er_mapping_samples.md`** & **`er_mapping_samples.csv`**: Entity mapping examples
       - Shows original values that map to same canonical entity
       - Format: Up to 2 examples per column with highest unique→canonical ratios
       - Purpose: Manual validation and quality assessment of ER rules
    
    📊 Analysis Scope:
    - **ER Key Columns**: `pipeline_name`, `connecting_pipeline`, `connecting_entity`, `loc_name`
    - **Pre-ER Data**: Uses S2 output (pre-entity resolution) for baseline metrics
    - **Post-ER Data**: Uses S4 output (with canonical columns) for final metrics
    - **Reduction Calculation**: `(1 - canonical/unique) × 100%` per column
    
    🎯 Implementation:
    - **Performance**: Loads minimal columns only for memory efficiency
    - **Visualization**: Plotly preferred with Matplotlib fallback
    - **Export Options**: PNG (preferred), HTML (fallback), auto-cleanup of deprecated formats
    - **Error Handling**: Graceful degradation if any visualization fails
    
    Args:
        pre_er_path: Pre-ER dataset path (`temp/S2_imputed_nonkeys/with_flags.parquet`)
        post_er_path: Post-ER dataset path (`temp/S4_post_er/with_er.parquet`)
        report_root: Output directory root (`data_transformed/`)
        
    Side Effects:
        - Creates `{report_root}/diagnostics/` and `{report_root}/diagnostics/plots/` directories
        - Saves 3-4 files: CSV, PNG/HTML, MD, optional CSV
        - Logs file creation paths and warnings for any failures
        - Removes deprecated visualization files (pie charts, scatter plots)
        
    Example:
        >>> pre_er = Path("temp/S2_imputed_nonkeys/with_flags.parquet")
        >>> post_er = Path("temp/S4_post_er/with_er.parquet") 
        >>> report_root = Path("data_transformed")
        >>> _generate_er_diagnostics_and_plots(pre_er, post_er, report_root)
        >>> # Creates: data_transformed/diagnostics/er_key_columns_diagnostics.csv
        >>> # Creates: data_transformed/diagnostics/plots/er_reduction_grouped_bars.png
        >>> # Creates: data_transformed/diagnostics/er_mapping_samples.md
    """
    report_dir = report_root / "diagnostics"
    plots_dir = report_dir / "plots"
    report_dir.mkdir(parents=True, exist_ok=True)
    plots_dir.mkdir(parents=True, exist_ok=True)

    key_columns = [
        "pipeline_name",
        "connecting_pipeline",
        "connecting_entity",
        "loc_name",
    ]
    canonical_map = {
        "pipeline_name": "er_pipeline_name_canonical",
        "connecting_pipeline": "er_connecting_pipeline_canonical",
        "connecting_entity": "er_connecting_entity_canonical",
        "loc_name": "er_loc_name_canonical",
    }

    # Load minimal columns only for efficiency
    pre_cols: List[str] = key_columns
    # For mapping samples we need both raw and canonical from the post-ER dataset
    post_cols_full: List[str] = key_columns + list(canonical_map.values())

    pre_df = pd.read_parquet(pre_er_path, columns=pre_cols)
    post_df = pd.read_parquet(post_er_path, columns=post_cols_full)

    stats_rows: List[Dict[str, Any]] = []
    total_unique = 0
    total_entities = 0

    for raw_col in key_columns:
        canon_col = canonical_map[raw_col]
        non_null_rows = int(pre_df[raw_col].notna().sum())
        unique_raw = int(pre_df[raw_col].nunique(dropna=True))
        unique_canon = int(post_df[canon_col].nunique(dropna=True))
        reduction_pct = 0.0 if unique_raw == 0 else (1 - unique_canon / max(unique_raw, 1)) * 100.0

        stats_rows.append({
            "column": raw_col,
            "rows_non_null": non_null_rows,
            "unique_raw": unique_raw,
            "canonical_entities": unique_canon,
            "reduction_unique_to_entities_pct": round(reduction_pct, 2),
        })

        total_unique += unique_raw
        total_entities += unique_canon

    stats_df = pd.DataFrame(stats_rows)
    stats_csv = report_dir / "er_key_columns_diagnostics.csv"
    stats_df.to_csv(stats_csv, index=False)
    logger.info("ER diagnostics written → {}", stats_csv)

    # 1) Grouped bar chart (Plotly preferred): rows vs unique vs entities (per column)
    try:
        x = stats_df["column"].tolist()
        rows_vals = stats_df["rows_non_null"].tolist()
        uniq_vals = stats_df["unique_raw"].tolist()
        ent_vals = stats_df["canonical_entities"].tolist()

        if _HAVE_PLOTLY:
            fig = go.Figure()
            fig.add_trace(go.Bar(name="rows (non-null)", x=x, y=rows_vals, marker_color="#1f77b4"))
            fig.add_trace(go.Bar(name="unique (raw)", x=x, y=uniq_vals, marker_color="#ffbf00"))
            fig.add_trace(go.Bar(name="entities (canonical)", x=x, y=ent_vals, marker_color="#2ca02c"))
            fig.update_layout(
                barmode="group",
                title="ER effect per key column (log-scale): rows → unique → entities",
                xaxis_title="Key column",
                yaxis_title="Count (log)",
                yaxis_type="log",
                legend_title="Series",
                template="plotly_white",
            )
            out_png = plots_dir / "er_reduction_grouped_bars.png"
            try:
                # Requires kaleido; if unavailable, fall back to HTML and Matplotlib
                fig.write_image(str(out_png), scale=2)
                logger.info("Saved plotly PNG → {}", out_png)
            except Exception as e_png:
                out_html = plots_dir / "er_reduction_grouped_bars.html"
                fig.write_html(str(out_html))
                logger.warning("Plotly PNG export failed ({}). Saved HTML instead: {}", e_png, out_html)
                # Matplotlib fallback PNG (log scale)
                try:
                    import numpy as _np
                    idx = range(len(x))
                    bar_width = 0.27
                    plt.figure(figsize=(12, 6))
                    plt.bar([i - bar_width for i in idx], rows_vals, width=bar_width, label="rows (non-null)", color="#1f77b4")
                    plt.bar(idx, uniq_vals, width=bar_width, label="unique (raw)", color="#ffbf00")
                    plt.bar([i + bar_width for i in idx], ent_vals, width=bar_width, label="entities (canonical)", color="#2ca02c")
                    plt.yscale("log")
                    plt.title("ER effect per key column (log-scale): rows → unique → entities")
                    plt.xlabel("Key column")
                    plt.ylabel("Count (log)")
                    plt.xticks(list(idx), x, rotation=20)
                    plt.legend()
                    plt.tight_layout()
                    plt.savefig(out_png, dpi=150)
                    plt.close()
                    logger.info("Saved Matplotlib fallback PNG → {}", out_png)
                except Exception as e_mpl:
                    logger.warning("Matplotlib fallback failed: {}", e_mpl)
        else:
            # Matplotlib-only grouped bars with log scale for visibility
            idx = range(len(x))
            bar_width = 0.27
            plt.figure(figsize=(12, 6))
            plt.bar([i - bar_width for i in idx], rows_vals, width=bar_width, label="rows (non-null)", color="#1f77b4")
            plt.bar(idx, uniq_vals, width=bar_width, label="unique (raw)", color="#ffbf00")
            plt.bar([i + bar_width for i in idx], ent_vals, width=bar_width, label="entities (canonical)", color="#2ca02c")
            plt.yscale("log")
            plt.title("ER effect per key column (log-scale): rows → unique → entities")
            plt.xlabel("Key column")
            plt.ylabel("Count (log)")
            plt.xticks(list(idx), x, rotation=20)
            plt.legend()
            plt.tight_layout()
            out_path = plots_dir / "er_reduction_grouped_bars.png"
            plt.savefig(out_path, dpi=150)
            plt.close()
            logger.info("Saved plot → {}", out_path)
    except Exception as e:
        logger.warning("Failed to create grouped bar plot: {}", e)

    # Remove previous pie if exists (no longer meaningful)
    try:
        pie_path = plots_dir / "er_overall_reduction_pie.png"
        if pie_path.exists():
            pie_path.unlink(missing_ok=True)  # type: ignore[arg-type]
    except Exception:
        pass

    # Scatter plot removed by request; clean up any prior artifact if present
    try:
        scatter_path = plots_dir / "er_unique_vs_entities_scatter.png"
        if scatter_path.exists():
            scatter_path.unlink(missing_ok=True)  # type: ignore[arg-type]
    except Exception:
        pass

    # 3) Mapping samples table: show examples of uniques that map to the same canonical per key column
    try:
        lines_md: List[str] = ["# ER Mapping Samples (raw uniques → canonical)", ""]
        rows_collect: List[Dict[str, Any]] = []
        for raw_col in key_columns:
            canon_col = canonical_map[raw_col]
            # Group by canonical; find those with >1 unique raw names
            subset = post_df[[raw_col, canon_col]].dropna()
            grp = subset.groupby(canon_col)[raw_col].nunique().reset_index(name="unique_count")
            # pick up to 2 canonical values with highest unique_count >= 2
            candidates = grp[grp["unique_count"] >= 2].sort_values("unique_count", ascending=False).head(2)
            lines_md.append(f"## {raw_col} → {canon_col}")
            if candidates.empty:
                lines_md.append("No multi-unique mappings found.")
                lines_md.append("")
                continue
            for _, row in candidates.iterrows():
                canon_val = row[canon_col]
                examples = (subset[subset[canon_col] == canon_val][raw_col].dropna().astype(str).unique().tolist())
                examples = examples[:3]
                rows_collect.append({
                    "column": raw_col,
                    "canonical_value": canon_val,
                    "unique_examples": ", ".join(examples),
                    "unique_count": int(row["unique_count"]),
                })
                lines_md.append(f"- Canonical: {canon_val}")
                lines_md.append(f"  - Uniques: {', '.join(examples)}")
            lines_md.append("")
        # Write Markdown and CSV
        samples_md = report_dir / "er_mapping_samples.md"
        samples_csv = report_dir / "er_mapping_samples.csv"
        samples_md.write_text("\n".join(lines_md))
        if rows_collect:
            pd.DataFrame(rows_collect).to_csv(samples_csv, index=False)
        logger.info("Saved mapping samples → {}{}", samples_md, f", {samples_csv}" if rows_collect else "")
    except Exception as e:
        logger.warning("Failed to create mapping samples: {}", e)


def get_canonical_dataset_info() -> Dict[str, Any]:
    """
    📋 Returns metadata about the canonical dataset without loading it into memory.
    
    Provides quick dataset information for validation, monitoring, and debugging:
    
    📊 Metadata Included:
    - **`exists`**: Boolean indicating if file exists
    - **`path`**: Full path to canonical dataset file
    - **`columns`**: List of all column names (if readable)
    - **`column_count`**: Total number of columns
    - **`dtypes`**: Dictionary of column→data type mappings
    - **`file_size_bytes`**: File size in bytes
    - **`file_size_mb`**: File size in megabytes (rounded to 2 decimals)
    
    ⚡ Performance:
    - **Fast Operation**: Uses polars lazy scanning (no data loading)
    - **Minimal Memory**: Only reads schema metadata, not actual data
    - **Error Handling**: Graceful degradation if file corrupted/unreadable
    
    🎯 Use Cases:
    - Dataset validation before processing
    - Monitoring dataset growth/changes
    - Debugging pipeline issues
    - API endpoints for dataset status
    
    Returns:
        Dict[str, Any]: Dataset metadata dictionary
        
        If file exists and readable:
        ```python
        {
            "exists": True,
            "path": "results/preprocessing/canonical_dataset.parquet",
            "columns": ["eff_gas_day", "pipeline_name", ..., "entity_id"],
            "column_count": 34,
            "dtypes": {"eff_gas_day": "Date", "pipeline_name": "String", ...},
            "file_size_bytes": 2457600000,
            "file_size_mb": 2342.19
        }
        ```
        
        If file missing:
        ```python
        {
            "exists": False,
            "path": "results/preprocessing/canonical_dataset.parquet"
        }
        ```
        
        If file corrupted/unreadable:
        ```python
        {
            "exists": True,
            "path": "results/preprocessing/canonical_dataset.parquet", 
            "error": "Could not read dataset info: [specific error message]"
        }
        ```
        
    Example:
        >>> info = get_canonical_dataset_info()
        >>> if info["exists"]:
        ...     print(f"Dataset: {info['file_size_mb']} MB, {info['column_count']} columns")
        ... else:
        ...     print("Dataset not found - run main() to create it")
    """
    canonical_path = Path("results/preprocessing/canonical_dataset.parquet")
    
    if not canonical_path.exists():
        return {
            "exists": False,
            "path": str(canonical_path)
        }
    
    try:
        # Get basic info without loading full dataset
        df = pl.scan_parquet(canonical_path)
        schema = df.schema
        
        # Sample a few rows to get actual row count
        sample = df.limit(1).collect()
        
        return {
            "exists": True,
            "path": str(canonical_path),
            "columns": list(schema.keys()),
            "column_count": len(schema),
            "dtypes": {k: str(v) for k, v in schema.items()},
            "file_size_bytes": canonical_path.stat().st_size,
            "file_size_mb": round(canonical_path.stat().st_size / (1024*1024), 2)
        }
        
    except Exception as e:
        return {
            "exists": True, 
            "path": str(canonical_path),
            "error": f"Could not read dataset info: {e}"
        }


if __name__ == "__main__":
    """
    🚀 Direct script execution entry point.
    
    Runs the complete preprocessing pipeline when file is executed directly.
    Useful for testing, debugging, or manual pipeline runs.
    
    Usage:
        python -m src.preprocessing.canonical_dataset
        # OR
        python src/preprocessing/canonical_dataset.py
        
    Behavior:
        1. Runs main() function (lazy execution - only if needed)
        2. Reports final canonical dataset path and basic info
        3. Logs all pipeline stages via loguru
        4. Exits with code 0 on success, 1 on failure
    """
    logger.info("🚀 Starting canonical dataset preprocessing pipeline...")
    
    try:
        canonical_path = main()
        info = get_canonical_dataset_info()
        
        print(f"\n🎉 SUCCESS! Canonical dataset ready at: {canonical_path}")
        if info.get("exists"):
            print(f"📊 Dataset: {info.get('file_size_mb', 'unknown')} MB, {info.get('column_count', 'unknown')} columns")
        
        logger.info("✅ Preprocessing pipeline completed successfully")
        
    except Exception as e:
        logger.error("❌ Preprocessing pipeline failed: {}", e)
        print(f"\n❌ ERROR: {e}")
        import traceback
        traceback.print_exc()
        exit(1)
