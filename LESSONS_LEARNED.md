# Lessons learned

## Column reference (concise)
- Aliases: `state` ≈ `state_abb`; `county` ≈ `county_name` (prefer `state_abb`/`county_name` when present).

| Column | Type | Uniques | Nulls | Notes / examples |
|--------|------|---------|-------|------------------|
| pipeline_name | string | ≈169 | 0% | e.g., "ANR Pipeline Company"; reporting system name |
| loc_name | string | ≈17,528 | 0% | e.g., "ACADIA 2 INT DEL"; interconnect/delivery point |
| connecting_pipeline | string | ≈286 | ≈78.2% | Often same counterparty as `connecting_entity`; e.g., "Kinder Morgan Louisiana Pipeline LLC" |
| connecting_entity | string | ≈4,815 | ≈12.5% | Business name; e.g., "Kinder Morgan Louisiana" |
| eff_gas_day | date | ≈1,334 | 0% | Jan 2022–Jul 2025 range; gas day basis |
| state / state_abb | string | — | ≈2.5% (`state_abb`) | e.g., TX, PA, NY; primary geo dimension |
| county / county_name | string | — | ≈10.4% | e.g., "ACADIA"; secondary geo dimension |
| scheduled_quantity | number | — | mixed | Highly skewed; zeros meaningful; median ≈1, max ≈284,000,000 |
| rec_del_sign | integer | {-1, 1} | 0% | +1 receipt (into system), -1 delivery (out) |
| category_short | string | — | — | Delivery point type; e.g., LDC, Interconnect, Production |

## Data and domain insights
- Dataset scope: 23.8M records; Jan 2022–Jul 2025; volumes in MCF; receipts (+1) vs deliveries (-1).
- Counterparty fields are often redundant: `connecting_pipeline` and `connecting_entity` refer to the same party in many dual-filled rows (≈19.9%); high similarity ≥80% in ≈77.9%. Null rates: `connecting_pipeline` ≈78.2%, `connecting_entity` ≈12.5%.
- Missing coordinates are 100% null; use `state_abb` and `county_name` for geography. Zero volumes are meaningful, not errors.
- Pipeline identity matters for network topology, bottleneck analysis, and routing between systems.

## Analytical learnings
- Always apply log transformation before any volume/netflow calculation to stabilize extremes and enable comparison.
- Rolling-window sensitivity: shorter windows increase spike/dip detection; 7-day improved sensitivity by ≈51%. Longer windows (60/90-day) can mask certain events; 30-day produced the highest July 2023 z-score.
- Layered anomaly detection works best:
  - Spikes/dips: trailing-only rolling z-score (no look-ahead) with re-baseline rule (k consecutive breaches ⇒ accept new mean/σ).
  - Level shifts: change-point detection (Kats CUSUM/BOCPD, ruptures PELT/Binseg) or Page-Hinkley for fast online detection.
  - Sustained departures: optional forecast-residual checks (Prophet PI violations for m consecutive days).
- Visual prominence ≠ statistical significance; enforce statistical thresholds to avoid false positives.
 - Empirical result on this dataset: rolling z-score produced the most reliable anomaly detections on daily netflow; Page-Hinkley and ruptures PELT underperformed for our objectives (more false or unhelpful flags).

## Entity resolution
- Multi-stage matching (exact → fuzzy → NER) with cross-column validation is effective; assign canonical IDs and human-readable canonical names.
- Quality targets: >95% entity coverage, >90% accuracy, <5% manual review.

## Implementation fixes
- Resolved character-splitting bug in canonical mapping by iterating key–value pairs correctly; eliminated single-character artifacts.

## Performance and engineering
- Reliability improved with multi-engine path (DuckDB → Polars → manual fallback) and lazy evaluation with grouped aggregations (sub-second deterministic queries).
- Use absolute paths; never commit datasets; handle large data via chunking and caching.


## Pandas performance optimization (CRITICAL)
- **Python loops with pandas are extremely slow**: Never use `for i, (date, value) in enumerate(s.items())` with `.iloc[i]` access - can hang indefinitely on large data
- **Vectorize everything**: Replace Python loops with pandas boolean indexing and vectorized operations - achieved 1000x+ speedup (infinite hang → 20 seconds)
- **Avoid row-by-row processing**: Instead of building lists of dicts in loops, create DataFrames directly with all columns at once
- **Efficient DataFrame combination**: Use `pd.concat(dataframes, ignore_index=True)` instead of extending lists and converting
- **Direct operations**: Compute derived columns using vectorized operations: `z_scores[valid_std] = (s[valid_std] - roll_mean[valid_std]) / roll_std[valid_std]`
- **Memory efficiency**: Avoid unnecessary `.copy()` operations; use views and column-wise operations to reduce memory pressure
- **Result collection**: When processing multiple datasets, collect DataFrames and concatenate at the end rather than building intermediate lists
- **Boolean operations**: Use `(condition1) & (condition2)` for compound boolean indexing instead of nested if statements in loops

## Agent system integration and debugging

### Critical agent failure resolution (September 2025)
- **Issue**: Two production agents failing with KeyError exceptions blocking system functionality
- **Root causes identified**:
  1. **Anomaly Agent**: Data structure mismatch - `tool_result["summary"]` expected but structure was nested/different
  2. **News Agent**: Type mismatch - DataFrame returned where dictionary expected for entity counting
- **Resolution approach**: Defensive programming with fallback logic and proper type conversion
- **Impact**: Restored 100% agent availability (from 66% system functionality to full operation)
- **Prevention**: Always validate data structure assumptions and implement graceful fallbacks
- **Lesson**: Integration points between agents and tools are critical failure vectors requiring robust error handling

### Production CLI and user experience  
- **EOF handling**: Interactive sessions require proper EOFError and KeyboardInterrupt handling for graceful exits
- **Agent architecture**: Modular design with specialized agents prevents feature overlap and enables focused development
- **Processing modes**: Dual LLM/keyword processing provides both intelligence and speed/reliability options
- **Error messaging**: Specific error handling (like KeyError exceptions) accelerates debugging vs generic failures

### Data source management
- **Agent isolation**: Different agents can use different data sources (raw vs canonical) without cross-contamination
- **Results vs input separation**: Agents should only write to results/ never read from it to avoid circular dependencies
- **Path management**: Centralized path utilities prevent hardcoded file references and enable environment flexibility

### Advanced debugging techniques (September 2025)
- **Hidden errors in try-catch blocks**: Exception handling can mask root causes - use debug logging to expose actual error messages
- **Variable scope issues**: Undefined variables like `DATA_FILE` vs `canonical_file` cause runtime NameError exceptions that break agent execution
- **Output truncation dangers**: Using `| head -N` on long-running processes kills analysis before completion, simulating failures
- **Directory path mismatches**: Agent result parsing must use same directory structure as analysis tools (e.g. `pipeline_rolling_zscore_rollingWindow=30/`)
- **Debug logging strategy**: Add temporary debug prints to trace data structures through complex agent workflows, then remove after fixes
- **Integration testing importance**: Agent-to-tool communication has many failure points requiring end-to-end validation
- **Keyword priority order matters**: In StubQueryProcessor, more specific keywords (anomaly) should be checked before broader keywords (trend, pipeline) to prevent mismatched intent detection
- **Centralized configuration critical**: Never hardcode ports anywhere in the system - use centralized config files (dashboard_ports.json) and utility functions (get_dashboard_port()) to prevent conflicts and enable proper multi-dashboard architecture. This includes agent code, dashboard scripts, documentation strings, and README files. All dashboard components must use the same centralized port management system.

## Dashboard architecture and performance optimization (September 2025)

### File organization and standardization
- **Single entry point principle**: Multiple dashboard files per component (dashboard.py, dash_app.py, run_dashboard.py) create massive confusion for users and developers
- **Naming standardization**: Using identical `run_dashboard.py` across all components eliminates guesswork and enables automation
- **Path management**: All agents must reference the same standardized paths to prevent module import failures
- **Documentation consistency**: README files and agent descriptions must reflect the single standardized interface

### Performance optimization through precomputation
- **Massive performance gains possible**: 302MB real-time dataset → 40.9 KB precomputed cache = 7,400x improvement
- **One-time preprocessing cost**: ~95 seconds preprocessing time pays off with instant dashboard loading forever
- **Cache file design**: JSON format with grouped statistics enables fast loading and easy debugging
- **Memory efficiency**: Use DataFrame views instead of `.copy()` during preprocessing to prevent memory bloat
- **Selective precomputation**: Only cache heavy groupby operations, not raw data transformations

### Mathematical transformations in visualizations  
- **Log transformation necessity**: Raw pipeline data has extreme values requiring signed log transformation: `sign(x) * log(1 + abs(x))`
- **Annotation positioning**: News event annotations must use same transformed scale as the underlying data plots
- **Combined visualizations**: Multiple related metrics (net flow + scheduled quantity) work better in single figures than separate subplots
- **Axis labeling clarity**: Log-transformed axes require explicit labeling to prevent user confusion

### LLM agent integration lessons
- **Natural language success**: Simple phrases like "Launch X dashboard" achieve 100% success rate with LLM processing
- **Intent classification**: Dashboard launching is distinct intent category requiring specific tool mapping
- **Agent modularity**: Each dashboard agent should handle only its specific dashboard, not multiple components
- **Error messaging**: Specific failure messages ("No module named X") enable rapid debugging vs generic failures

### Centralized configuration management
- **Port management**: Never hardcode ports in any system component - agents, dashboards, documentation, or README files
- **Configuration utility functions**: Central `get_dashboard_port()` functions prevent hardcoded references
- **Multi-dashboard coordination**: Centralized port management enables running 4+ dashboards simultaneously without conflicts
- **Documentation synchronization**: All README files must reference centralized config, not specific port numbers

## Code formatting and readability
- **Multi-line string indentation**: Always properly indent content within multi-line strings to match the surrounding code context. Bad example:
  ```python
  response = f"""
  **Title:**
  - Item 1
  - Item 2"""
  ```
  Good example:
  ```python
  response = f"""
          **Title:**
          - Item 1
          - Item 2"""
  ```
- **Modular design**: Code must be independent, modular, functional, easy to read, follow, use, and understand
- **Main guards**: Always include main function and main guard (`if __name__ == "__main__": main()`) for all executable scripts

## Preprocessing pipeline (S0.5→S1→S2→S3→S4)
- **Purpose**: Creates the canonical dataset from raw data (`data/pipeline_data.parquet` → `data_transformed/canonical_dataset.parquet`)
- **S0.5 Coverage gating**: Applies temporal filter (`eff_gas_day < '2025-08-01'`) + geographic filter (US states only)
- **S1 Hygiene**: Normalizes text keys for ER, enforces types, removes exact duplicates
- **S2 Missing data**: Imputes non-ER columns using median/mode, adds `*_imputed_pre_er` flags
- **S3 Entity resolution**: Creates canonical mappings using multi-stage matching (exact → fuzzy → NER)
- **S4 Apply ER**: Adds canonical columns (`er_*_canonical`) to the dataset using entity mappings
- **Output**: Canonical dataset with ER columns, ready for all downstream analysis
- **Path management**: All file paths centralized in `src/utils/paths.py` for modularity and consistency



Entity resolution (added post-ER):
- `entity_id` (string): stable canonical ID
- `entity_name_canonical` (string): human-readable canonical name
- `er_confidence` (number [0,1])
- `er_status` (accepted, review, rejected, unresolved)

Canonical columns (operational meanings):
- `er_pipeline_name_canonical`: Canonical pipeline system name mapped from `pipeline_name`.
- `er_connecting_pipeline_canonical`: Canonical pipeline name mapped from `connecting_pipeline` when counterparty is a pipeline.
- `er_connecting_entity_canonical`: Canonical business/legal entity mapped from `connecting_entity` (may differ from connecting pipeline when counterparty is not a pipeline system).
- `er_loc_name_canonical`: Canonical location/interconnect label mapped from `loc_name`.

Additional data details (moved succinctly)
- Transaction types: receipts vs deliveries; volume unit MCF.
- Data coverage: all US states and counties; August 2025 excluded due to incomplete records (`eff_gas_day < '2025-08-01'`).
- Dual-identifier insight: In ≈19.9% rows where both counterparty fields are filled, they identify the same party with different naming conventions.
