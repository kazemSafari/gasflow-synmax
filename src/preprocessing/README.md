# 🔧 Preprocessing Pipeline Documentation

## 🎯 Purpose
Build and validate the authoritative post-ER (Entity Resolution) dataset used by all downstream analysis modules. This dataset serves as the single source of truth for pipeline analysis after comprehensive data cleaning and entity canonicalization.

## 📊 Complete Data Flow Overview
```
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
```

## 🚀 Entry Points & Usage

### Primary Entry Point
**File:** `src/preprocessing/canonical_dataset.py`  
**Function:** `main()`  
**Usage:**
```python
# Python API
from src.preprocessing.canonical_dataset import main
canonical_path = main()  # Lazy execution - only runs if needed
print(f"Dataset ready: {canonical_path}")
```

**Direct Script Execution:**
```bash
# Direct execution (recommended)
python src/preprocessing/canonical_dataset.py

# Alternative: Module execution (requires package setup)
python -m src.preprocessing.canonical_dataset
```

### Quick Dataset Info
```python
from src.preprocessing.canonical_dataset import get_canonical_dataset_info
info = get_canonical_dataset_info()
print(f"Dataset: {info['file_size_mb']} MB, {info['column_count']} columns")
```

## 📥📤 Inputs & Outputs

### Inputs
- **Raw Data:** `data/pipeline_data.parquet` (23.8M rows × 25+ columns)
- **ER Configuration:** `config/entity_resolution.json` (fuzzy matching thresholds, rules)

### Outputs
- **Canonical Dataset:** `data_transformed/canonical_dataset.parquet` (22.4M rows × 34 columns)
- **ER Diagnostics:** `data_transformed/diagnostics/` (CSV statistics + PNG visualizations)
- **ER Lookup Table:** `results/preprocessing/S3_entity_resolution/unified_entity_lookup.csv`
- **Intermediate Temps:** `results/preprocessing/temp/` (auto-cleaned after completion)

## 🔧 Pipeline Stages (S0.5→S1→S2→S3→S4)

### Stage S0.5: Coverage Gating 🚪
**Purpose:** Apply temporal and geographic filters to ensure sufficient coverage for analysis  
**Input:** Raw data (23.8M rows) → **Output:** Gated data (22.8M rows)  

**Filtering Logic:**
- **Temporal Filter:** Remove records where `eff_gas_day >= '2025-08-01'` (future dates)
- **Geographic Filter:** Keep only US states (50 states + DC), normalize state names
- **File:** `src/preprocessing/stages/s0_5_gating.py`
- **Impact:** ~1M future/invalid records removed

### Stage S1: Text Hygiene 🧹  
**Purpose:** Normalize ER key columns and remove exact duplicate rows  
**Input:** Gated data (22.8M rows) → **Output:** Clean data (22.4M rows)

**Text Normalization (ER Keys Only):**
- **Columns:** `pipeline_name`, `loc_name`, `connecting_pipeline`, `connecting_entity`
- **Normalization:** Unicode NFKC, trim whitespace, lowercase conversion
- **Deduplication:** Remove exact duplicate rows (all columns identical)
- **File:** `src/preprocessing/stages/s1_hygiene.py`
- **Impact:** ~401K duplicates removed (~1.7% reduction)

### Stage S2: Missing Data Handling 🔧
**Purpose:** Conservative imputation for non-ER columns while preserving ER keys  
**Input:** Clean data (22.4M rows) → **Output:** Imputed data (22.4M + flags)

**Imputation Strategy:**
- **🚫 ER Keys (Preserved Untouched):** `pipeline_name`, `loc_name`, `connecting_pipeline`, `connecting_entity`, `eff_gas_day`, `rec_del_sign`
- **✅ Non-ER Columns (Imputed):** 
  - **Numeric:** Fill missing with median (robust to outliers)
  - **Text/Categorical:** Fill missing with "Unknown" placeholder
- **Tracking:** Add `*_imputed_pre_er` boolean flag columns
- **File:** `src/preprocessing/stages/s2_missing.py`
- **Impact:** Additional imputation flag columns added, complete data for downstream analysis

### Stage S3: Entity Resolution 🏷️
**Purpose:** Multi-stage fuzzy and semantic matching to create canonical entity mappings  
**Input:** Imputed data (22.4M rows) → **Output:** Entity lookup CSV

**Multi-Stage Matching Process:**
1. **Exact Matching:** Perfect string matches after normalization
2. **Fuzzy Matching:** RapidFuzz with 92% similarity threshold, multiprocessing enabled
3. **Semantic Matching:** spaCy NLP for contextual similarity (energy domain)
4. **Cross-Column Matching:** Link entities across different column types (pipeline ↔ connecting_pipeline)

**Implementation:**
- **Engine:** `OptimizedEntityResolver` from `src/entity_recognition/core/optimized_entity_resolver.py`
- **Performance:** Multiprocessing enabled, ~5-8 minutes processing time
- **Impact:** 21,777 → 19,483 entities (10.5% reduction across all ER columns)

### Stage S4: Apply ER Columns 📋
**Purpose:** Attach canonical ER columns to dataset using lookup table from S3  
**Input:** Imputed data + Entity lookup → **Output:** Final dataset (22.4M × 34 cols)

**Added ER Columns:**
- **Per-Column Canonicals:** `er_pipeline_name_canonical`, `er_connecting_pipeline_canonical`, etc.
- **Entity IDs:** `er_*_entity_id` (stable SHA-1 hash, 16 chars)
- **Confidence Scores:** `er_*_confidence` (1.0=exact, 0.95=normalized, 0.80=fuzzy, <0.80=low)
- **Primary Entity:** `entity_name_canonical`, `entity_id` (defaults to connecting_entity, fallback to pipeline_name)
- **Status:** `er_status` ("exact", "normalized", "fuzzy", "low", "unknown")

**File:** `src/entity_recognition/apply_er.py`

## 🏗️ Architecture Patterns

### Lazy Execution
- **Behavior:** Only runs pipeline if dataset missing or fails validation
- **Validation:** Checks ER columns exist and have >80% coverage
- **Performance:** Full pipeline ~10-15 minutes, validation only ~seconds

### Modular Stages
- **Independence:** Each stage has clear inputs/outputs, can run standalone
- **Error Handling:** Validates stage outputs exist before proceeding
- **Location:** Individual stages under `src/preprocessing/stages/`

### Auto Cleanup
- **Temp Directory:** `results/preprocessing/temp/` created for intermediate files
- **Cleanup:** Temporary files automatically removed after completion
- **Persistence:** S3 ER outputs saved to stable `results/preprocessing/S3_entity_resolution/` location

### Rich Logging
- **Framework:** loguru for structured logging
- **Metrics:** Row counts, column counts, timing, reduction percentages
- **Progress:** Detailed stage-by-stage progress reporting

### Data Preservation
- **ER Key Preservation:** Original ER columns untouched until S4 application
- **Auditability:** Imputation flags track all data modifications
- **Consistency:** Stable entity IDs ensure consistent results across runs

## 🔍 Validation & Quality Assurance

### Dataset Validation (`_validate_canonical_dataset()`)
**Comprehensive validation checks:**
1. Dataset exists and is readable
2. Non-empty dataset (>0 rows)
3. Required ER columns present (`er_*_canonical`, `entity_name_canonical`, `entity_id`)
4. ER column coverage >80% (non-null values)
5. Original ER key columns preserved

### ER Diagnostics (`_generate_er_diagnostics_and_plots()`)
**Generated artifacts:**
- `er_key_columns_diagnostics.csv`: Quantitative ER statistics per column
- `er_reduction_grouped_bars.png`: Visual comparison chart (log-scale)
- `er_mapping_samples.md`: Entity mapping examples for manual validation

## ⚡ Performance Characteristics

- **Full Pipeline:** ~10-15 minutes for 23.8M rows
- **Validation Only:** ~5-10 seconds
- **Memory Usage:** ~8-12 GB peak during entity resolution
- **Parallelization:** Multiprocessing enabled for fuzzy matching
- **Storage:** Final dataset ~2.3 GB parquet file

## 🚀 Quick Test & Verification

### Test Pipeline (10M Sample)
```python
# Create 10M sample for testing
import pandas as pd
df = pd.read_parquet("data/pipeline_data.parquet")
sample = df.sample(n=10_000_000)
sample.to_parquet("data/pipeline_sample_10m.parquet")

# Update raw data path in pipeline config, then run
from src.preprocessing.canonical_dataset import main
canonical_path = main()
```

### Verify Output
```python
from src.preprocessing.canonical_dataset import get_canonical_dataset_info
info = get_canonical_dataset_info()
print(f"✅ Dataset: {info['file_size_mb']} MB, {info['column_count']} columns")

# Check ER columns exist
required_cols = ["entity_name_canonical", "entity_id", "er_status"]
missing = [col for col in required_cols if col not in info['columns']]
if not missing:
    print("✅ All required ER columns present")
else:
    print(f"❌ Missing ER columns: {missing}")
```

## 🐛 Troubleshooting

### Common Issues

1. **"Raw data not found"**
   - Verify `data/pipeline_data.parquet` exists
   - Check file permissions and path accessibility

2. **"Entity resolution config not found"**
   - Verify `config/entity_resolution.json` exists
   - Check JSON syntax and required configuration keys

3. **"Validation failed"**
   - Delete existing canonical dataset to force rebuild
   - Check logs for specific validation error details

4. **Memory errors during ER**
   - Reduce dataset size for testing
   - Ensure sufficient RAM (16GB+ recommended)
   - Check swap space availability

### Debug Mode
```bash
# Enable detailed logging
export LOGURU_LEVEL=DEBUG
python src/preprocessing/canonical_dataset.py
```

---

**📝 Note:** This preprocessing pipeline creates the foundation dataset for all downstream analysis. Changes to the pipeline stages may require rebuilding the canonical dataset and re-running all dependent analyses.

