# Entity Recognition / Resolution (🧩)

- Purpose: Resolve and standardize entities for downstream analysis; apply ER to datasets.
- Entrypoints: `run_entity_resolution.py`, `apply_er.py`
- In/Out:
  - In: canonical parquet/df from `preprocessing/`
  - Out: ER mappings, standardized columns, applied datasets
- Tree:
  - `core/` – resolver implementation(s)
  - `matchers/` – semantic/fuzzy/cross-column matchers
  - `registries/` – registry fetching utilities
  - `run_entity_resolution.py` – batch resolving runner
  - `apply_er.py` – apply ER mappings to a dataset
