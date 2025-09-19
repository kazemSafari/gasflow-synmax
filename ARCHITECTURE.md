# Project Foundation & Architectural Decisions

## Project Purpose
The purpose of this project is to build a **chatbot interface** for interacting with data stored in `data/` and addressing the requirements outlined in `ASSIGNMENT.md`. While the assignment is loosely defined, the actual implementation is non-trivial and requires a suite of analytical tools. I have developed several such tools and now need to establish a framework for integrating and testing them.

## Integration Strategy
- Use either a **stub planner** or an **LLM call** (via OpenAI API key) to route queries through the chatbot.
- Ensure the chatbot can call at least five existing tools and handle questions using them.
- Extend the existing base in `temp-llm-agent/` to support tool integration, allowing me to focus on adding new tools.
- Add tools incrementally:
  - Each tool is a Python module (functions + classes).
  - Each must have complete docstrings describing inputs, outputs, functionality, and column usage.
  - Integration must be validated step by step to confirm compatibility with the chatbot.

## Architectural Decisions Summary

### 1. **Preprocessing Strategy: Pre-save Approach** ✅
**Decision**: Preprocess once → store results for runtime fetch

**Rationale**:
- 152MB dataset is manageable for complete preprocessing
- S0-S6 pipeline already handles this systematically  
- Assignment expects **speed (30% of score)** - pre-processed data ensures sub-second responses
- Existing `/results/runs/` contains processed artifacts

**Implementation**: Store canonical datasets after S4 (post-ER) as authoritative source

### 2. **Tool Integration: Blocking with Progress Updates** ⚡
**Decision**: Blocking execution with optional progress streaming

**Rationale**:
- Assignment evaluation is query-by-query - each needs complete response
- Existing `MainAgent.process_query()` already implements this pattern
- Add optional progress callbacks for operations >2 seconds

### 3. **News Search Integration: Local Index + External Fallback** 🔍  
**Decision**: Build local FAISS index with external API fallback

**Rationale**:
- Existing `anomaly_news_linker.py` and news research tools available
- FAISS already integrated in analytics system
- Local index provides speed; external APIs provide freshness
- Disk storage minimal compared to existing 152MB+ results

### 4. **Data Architecture: Single Canonical Reference** 📊
**Decision**: Single canonical dataset shared across tools

**Rationale**:
- Entity resolution system creates canonical identifiers
- Prevents inconsistencies between tools
- `post_er` pipeline produces authoritative dataset
- Tools apply additional filters but work from same base

### 5. **Testing Strategy: Integration-First with QA Framework** 🧪  
**Decision**: Start with integration tests using existing QA framework

**Rationale**:
- Existing `config/qa_gates.json` and test infrastructure available
- Assignment focuses on end-to-end query accuracy
- `tools/run_qa.py` provides testing foundation

### 6. **Entity Resolution Transformation: Load-Time Application** 🔄
**Decision**: Apply ER transformations at data loading, not per-analysis

**Rationale**:
- ER system produces `er_*_canonical` columns
- Canonical entities ensure consistency across analyses
- Runtime transformation would impact speed requirement (30% of score)

## Implementation Path
**Primary Integration Target**: `src/data_agent/` (more complete than `temp-llm-agent/`)

**Key Integration Tasks**:
1. **Tool Registry**: Map 15+ analytical modules to agent calls
2. **Canonical Dataset**: Consolidate post-ER pipeline results  
3. **News Integration**: Connect existing news tools with local FAISS indexing
4. **Performance Validation**: Ensure sub-second response times for deterministic queries

---

# Architecture Overview

## System Overview

### High-Level Architecture
```
User Query (Natural Language)
    ↓
Main Agent (Query Router & Orchestrator)
    ↓
Tool Selection Engine (Intent Analysis)
    ↓
Analytical Tools (6-Phase EDA Framework)
    ↓
Data Processing Layer (DuckDB + Polars + Arrow)
    ↓
Result Synthesis (Tables + Plots + Summaries)
    ↓
Human-Readable Output
```

### Core Components
- **Main Agent**: Orchestrates query execution and routes to specialized tools
- **EDA Framework**: 6-phase modular analysis system (P1-P6)
- **Data Pipeline**: 6-stage processing workflow (S0-S6) with QA gates
- **Entity Resolution**: Multi-stage pipeline for consistent entity identification
- **Data Layer**: DuckDB + Polars for high-performance analytics

### Technology Stack
- **Core Libraries**: Polars, DuckDB, FAISS, scikit-learn
- **Optional**: GeoPandas, NetworkX for spatial/network analysis
- **Scaling**: Multi-threading, Dask for distributed workloads, GPU acceleration

---

## Data Processing Pipeline

### Processing Stages (S0-S6)
```
Raw dataset (parquet)
    ↓
S0 — Preliminary profiling (health checks)
    ↓
S0.5 — Coverage gating (US states + counties; filter eff_gas_day < '2025-08-01')
    ↓
S1 — Raw hygiene (schema/types, normalization, deduplication)
    ↓
S2 — Missing-data handling (reports + conservative imputations)
    ↓
S3 — Entity resolution (canonical IDs, confidence, provenance)
    ↓
S4 — Post-ER consistency (within-entity dedupe + safe imputations)
    ↓
S5 — Post-ER EDA (entity-aware insights)
    ↓
S6 — Assignment analytics (patterns, anomalies, hypotheses)
    ↓
Artifacts for chatbot/QA indexing
```

**Design principle**: Run entity-agnostic checks first, resolve entities before entity-dependent insights, then dedupe/impute within resolved entities for coherent analysis.

### EDA Analysis Phases (P1-P6)
- **P1**: Dataset overview (shape, types, temporal window: eff_gas_day < '2025-08-01'; coverage: US states + counties)
- **P2**: Categorical analysis (pipelines, locations, geographic distribution)
- **P3**: Quantitative analysis (volumes, distributions, temporal trends)
- **P4**: Relationship analysis (correlations, network topology)
- **P5**: Advanced insights (anomaly detection, market structure)
- **P6**: Visualization (geographic heatmaps, time-series plots)

### Implementation Mapping
- **S0**: `src/temporal_analysis/eda/phases/eda_phase0_preliminary.py`
- **S3 (ER)**: `src/entity_recognition/core/optimized_entity_resolver.py`
- **S5 (EDA)**: 13 phase modules via `src/stages/s5_post_eda.py`
- **S6 (Analytics)**: `src/temporal_analysis/eda/phases/eda_phase5_*.py` + `src/stages/s6_analytics.py`
- **Debug Tools**: `src/debug/` for entity resolution troubleshooting

---

## Configuration & Policies

### Configuration Files
- `config/er_policy.json`: Entity resolution thresholds and policies
- `config/data_contracts.json`: Required columns and constraints
- `config/missing_data_policy.json`: Pre/post ER strategies and limits
- `config/analytics_schemas.json`: Standard tables for patterns/anomalies
- `config/qa_gates.json`: Stage pass/fail thresholds and outputs

### Critical Policies

#### Log Transformation Policy
- **ALL volume/netflow calculations MUST use log transformation**
- **Formula**: `sign(value) * log(1 + abs(value))` (implemented in `src.utils.formulas.log_transform`)
- **Rationale**: Extreme value compression, better cross-pipeline comparison
- **Implementation**: Apply before any calculations or visualizations

#### Canonical Data Policy
- **ALL analysis steps MUST use `data_transformed/canonical_dataset.parquet`**
- **Raw data in `data/` is IMMUTABLE and for reference only**
- **Data Source**: Use `src.utils.paths.get_canonical_data_file()` for consistent access
- **Rationale**: Ensures all analyses use cleaned, entity-resolved, consistent data
- **Implementation**: Import canonical file path, never hardcode data paths

#### Post-ER Data Schema
Key columns added after entity resolution (S4):
- `er_*_canonical`: Standardized entity names (human-readable)
- `er_*_entity_id`: Stable IDs for aggregation and joins
- `entity_name_canonical`: Primary counterparty name for analysis
- `entity_id`: Stable ID matching `entity_name_canonical`
- `er_confidence`: Match confidence score (future implementation)
- `er_status`: Resolution status (mapped/accepted/review/rejected)

##### Canonical column definitions (reference)
- `er_pipeline_name_canonical`: Canonicalized pipeline system name for each row’s `pipeline_name`.
- `er_connecting_pipeline_canonical`: Canonicalized pipeline name referenced in `connecting_pipeline` when the counterparty is another pipeline.
- `er_connecting_entity_canonical`: Canonicalized business/legal entity referenced in `connecting_entity` (counterparty that may or may not be a pipeline).
- `er_loc_name_canonical`: Canonicalized interconnect/location label derived from `loc_name`.
- `entity_name_canonical`: The primary counterparty canonical name for the row (single best canonical entity associated with the transaction).
- `entity_id`: Stable identifier associated with `entity_name_canonical` for joins and aggregation across tools.

---

## Anomaly Detection Framework

### Overview
Fast, practical workflow designed for natural gas pipeline time series to detect **spikes**, **temporary dips**, and **level shifts** (regime changes). Addresses the critical limitation where simple rolling z-score methods fail on persistent structural breaks.

### Problem Statement
Large FERC-scale series exhibit seasonality, short-term volatility, and persistent structural breaks. Traditional 30-day rolling z-score effectively flags transient spikes but **fails when series drops and stays at new baseline** due to rapid adaptation - the anomaly disappears after a few windows.

### Layered Detection Strategy

#### 1. Point Anomalies (Spikes/Dips)
- **Method**: Trailing-only rolling z-score (no look-ahead)
- **Enhancement**: Re-baseline rule (k consecutive breaches → accept new mean/σ)
- **Target**: Two sharp drops that rebound (point anomalies)

#### 2. Level Shifts (Regime Changes)  
- **Change-point detection**: 
  - **Kats** (Meta) detectors: `kats.detectors.cusum` / `kats.detectors.bocpd`
  - **ruptures**: Lightweight PELT/Binseg for mean/variance shifts
- **Page-Hinkley**: Online CUSUM variant for simple, fast shift detection
- **Target**: Sharp drops that stay down (structural breaks)

#### 3. Forecast-Residual Checks
- **Method**: Fit Prophet on pre-break behavior  
- **Alert**: Sustained prediction-interval violations (residuals outside bands for m consecutive days)
- **Target**: Systematic departures from expected patterns

### Technology Stack
- **Kats** (`kats>=0.1.0`): Rich TS toolkit from Meta (change-points, anomalies, forecasting)
- **Prophet** (`prophet>=1.1`): Forecasting with residual-based anomaly rules
- **ruptures** (`ruptures>=1.1.9`): Fast, simple change-point detection (PELT/Binseg)
- **Core**: pandas/numpy/matplotlib for data and visualization

### Implementation Guidelines
- **Primary**: `rolling_zscore` for rebound drops (spikes)  
- **Secondary**: `page_hinkley` and/or `ruptures_pelt` for level-shift drops
- **Optional**: `prophet_residual_test` for sustained forecast departures (if Prophet installed)

### Production-Ready Features
- **Layered approach**: Multiple detection methods for different anomaly types
- **No false positives**: Statistical rigor prevents over-alerting
- **Scalable**: Fast algorithms suitable for real-time monitoring
- **Configurable**: Adjustable thresholds and window sizes

---

## Domain context
See `LESSONS_LEARNED.md` for concise data/domain insights, column characteristics, and practical implications (network topology relevance, dual-identifier patterns, geographic handling, and unit/sign conventions). The architecture file focuses on system components and workflows.

---

## Recent Updates & Current Status

### Major Achievements (2025)
- ✅ **Complete S0-S6 pipeline** implemented and validated
- ✅ **Entity resolution system** with character splitting bug fixed  
- ✅ **Comprehensive EDA framework** generating 46+ visualization plots
- ✅ **Temporal analysis project** completed with business intelligence insights
- ✅ **Production-ready analytics** with log transformation policy

### Technical Fixes
#### Character Splitting Bug Fix (September 2025)
- **Issue**: Entity resolution incorrectly treating `Dict[str,str]` as `Dict[str,List[str]]`
- **Impact**: Single-character entries in canonical mappings instead of company names
- **Resolution**: Fixed loop iteration to handle key-value pairs correctly
- **Verification**: Complete elimination of character artifacts

#### Pipeline Validation
- **Status**: Full S0-S6 execution completed successfully
- **Output**: Complete validated results in `/results/runs/20250914_205212/`
- **Coverage**: All 13 EDA phase modules with 46+ visualizations

### Temporal analysis summary
Detailed findings, window-size sensitivity, and interpretation notes are maintained in `LESSONS_LEARNED.md` to avoid duplication and keep this file workflow-focused.

### Current Capabilities
- **Complete Interactive Agent System**: 6 specialized agents with unified CLI hub
- **Natural Language Processing**: LLM-powered and keyword-based query processing modes  
- **Production-Ready Dashboards**: Interactive Dash applications for visualization and analysis
- **Complete data processing**: From raw parquet to analysis-ready datasets
- **13 EDA phase modules**: Comprehensive visualizations with 46+ plots
- **Robust entity resolution**: >95% coverage target with canonical ID mapping
- **Advanced anomaly detection**: Multiple algorithms with layered detection strategies
- **Business intelligence**: Clustering, market structure analysis, and trend detection

### Agent Architecture (Production Ready)
- **Main Agent Hub** (`main.py`): Unified CLI for accessing all 6 specialized agents
- **Basic Data Exploration Agent**: Schema analysis, data quality, statistics, entity counting
- **Anomaly Detection Agent**: Rolling z-score analysis, yearly anomaly detection  
- **Trend Analysis Agent**: Multi-granularity temporal analysis with interactive dashboards
- **News Research Agent**: Timeline storytelling with news event integration
- **Behavioral Clustering Agent**: Pipeline behavioral profiling with K-means and PCA
- **Gas Flow Dashboard Agent**: Geographic flow visualization and state-level analysis

### Integration Features  
- **Dual Processing Modes**: LLM (OpenAI API) or keyword-based processing
- **Interactive & CLI Modes**: Both interactive selection and direct command-line access
- **Error Handling**: Robust error recovery with graceful degradation
- **Port Management**: Each dashboard uses dedicated ports to avoid conflicts
- **Data Source Isolation**: Agents use appropriate data sources without cross-contamination

### Next Steps
- User review of generated visualizations for refinements
- Performance optimization for larger datasets  
- Advanced ML integration (forecasting, real-time monitoring)

---

## Design Principles

- **Modularity**: Agent-as-orchestrator with specialized tools across 6-phase EDA framework
- **Reliability**: Deterministic-first execution using SQL/Polars/DuckDB for speed and consistency
- **Scalability**: High-performance analytics with DuckDB + Polars + Arrow; optional FAISS integration
- **Data Quality**: Entity resolution before analysis to prevent double-counting and aliasing
- **Performance**: Sub-second deterministic queries with lazy evaluation and grouped aggregations
- **Security**: Environment variables for secrets; never commit credentials to repository

**Status**: ✅ **FULLY OPERATIONAL** - Complete 6-phase EDA framework with validated entity resolution pipeline ready for production use.
