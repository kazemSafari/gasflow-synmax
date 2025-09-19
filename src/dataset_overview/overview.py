#!/usr/bin/env python3
"""
Dataset Overview Tool (High-Performance Edition)
- Vectorized aggregations (one pass per stat)
- Hash-based duplicate detection (memory-friendly)
- Arrow-powered selective column loading (skip excluded at read)
- Deterministic small sampling for previews (no .sample)
- Larger plots; minimal seaborn (matplotlib only)
"""

from pathlib import Path
from datetime import datetime
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from src.utils.paths import get_repo_root, results_dir, get_raw_data_file

# Optional: use pyarrow everywhere for lower RAM (pandas>=2.0 recommended)
# Note: Avoid dtype_backend="pyarrow" here; it may mask missingness/uniqueness.
PANDAS_ARROW_BACKEND = {}

try:
    import pyarrow.parquet as pq
    HAVE_PQ = True
except Exception:
    HAVE_PQ = False

# ---------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------
# Always use RAW data for dataset overview; this runs before preprocessing
DATA_FILE = get_raw_data_file()
OUTPUT_DIR = results_dir() / "dataset_overview"/"phase1_overview"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

EXCLUDED_COLS = {"latitude", "longitude", "country_name"}  # skip at read time
VIZ_MAX_ROWS = 20000  # cap for heatmap; keep plotting snappy
VIZ_STRIDE = 64       # downsample stride for visual samples

# Matplotlib: larger, cleaner plots
plt.style.use("default")
plt.rcParams.update({
    "figure.figsize": (14, 8),
    "font.size": 12,
    "axes.grid": True,
    "savefig.dpi": 150,
    "figure.max_open_warning": 0
})
plt.ioff()

# ---------------------------------------------------------------------
# Utilities
# ---------------------------------------------------------------------
def format_bytes(num_bytes: int) -> str:
    size = float(num_bytes)
    for unit in ["B","KB","MB","GB","TB","PB","EB"]:
        if size < 1024:
            return f"{size:.2f} {unit}"
        size /= 1024
    return f"{size:.2f} ZB"

# Name-driven kind (cheap). Fall back on dtype only when name is unknown.
def infer_column_kind(name: str, dtype: pd.api.extensions.ExtensionDtype | np.dtype) -> str:
    n = (name or "").lower()
    if n in {"pipeline_name","loc_name","connecting_pipeline","connecting_entity"}:
        return "infrastructure_identifier"
    if n in {"category_short"}:
        return "business_category"
    if n in {"state_abb","county_name"}:
        return "geographic_identifier"
    if n == "rec_del_sign":
        return "flow_direction"
    if n == "scheduled_quantity":
        return "volume_measure"
    if n == "eff_gas_day":
        return "operational_datetime"

    # cheap dtype-based fallbacks
    if pd.api.types.is_datetime64_any_dtype(dtype):
        return "datetime"
    if pd.api.types.is_bool_dtype(dtype):
        return "boolean"
    if pd.api.types.is_numeric_dtype(dtype):
        return "numeric"
    if pd.api.types.is_string_dtype(dtype) or pd.api.types.is_object_dtype(dtype):
        return "text"
    return "other"

def get_sample_values(series: pd.Series, n: int = 5) -> str:
    """Deterministic head-based preview; no random sampling, no full scans."""
    if series.hasnans:
        non_null = series[series.notna()]
    else:
        non_null = series
    if non_null.empty:
        return "All null"
    # convert small head to string (avoid expensive type casts on full column)
    head = non_null.head(n)
    return ", ".join([str(x)[:50] for x in head.tolist()])

# ---------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------
def analyze_dataset_overview():
    print("🔍 Phase 1.1: Dataset Overview (High-Performance)")
    print("=" * 70)

    if not DATA_FILE.exists():
        raise FileNotFoundError(f"Data file not found: {DATA_FILE}")

    # Discover columns with Arrow (so we can skip excluded at read time)
    if HAVE_PQ:
        schema = pq.read_schema(DATA_FILE)
        all_cols = [f.name for f in schema]
        usecols = [c for c in all_cols if c not in EXCLUDED_COLS]
    else:
        # Fallback: read once, then drop (slower, but robust)
        usecols = None

    print(f"📁 Loading (pyarrow columns) from: {DATA_FILE}")
    # Load canonical without dtype_backend to ensure accurate isna/nunique behavior
    df = pd.read_parquet(DATA_FILE, columns=usecols)

    # Also load RAW dataset to measure true missingness before S2 imputations
    raw_path = get_repo_root() / "data" / "pipeline_data.parquet"
    df_raw = None
    if raw_path.exists():
        try:
            df_raw = pd.read_parquet(raw_path, columns=usecols)
            # Align columns if needed
            analytical_cols_raw = [c for c in df_raw.columns if c not in EXCLUDED_COLS]
            if len(analytical_cols_raw) != len(df_raw.columns):
                df_raw = df_raw[analytical_cols_raw]
        except Exception:
            df_raw = None

    # If we couldn't skip at read time, drop now
    analytical_cols = [c for c in df.columns if c not in EXCLUDED_COLS]
    if len(analytical_cols) != len(df.columns):
        df = df[analytical_cols]

    print(f"✅ Loaded: {len(df):,} rows × {df.shape[1]} columns")
    print(f"🚫 Excluded columns: {sorted(list(EXCLUDED_COLS))}")

    # Memory footprint (deep only for object/string cols to keep it honest)
    mem_bytes = int(df.memory_usage(deep=True).sum())
    basic_info = {
        "total_rows": int(len(df)),
        "total_columns": int(df.shape[1]),
        "memory_usage_bytes": mem_bytes,
        "memory_usage_human": format_bytes(mem_bytes),
        "excluded_columns": sorted(list(EXCLUDED_COLS)),
        "analytical_columns": analytical_cols,
    }

    # -------- Vectorized data quality aggregations (single pass each) ------
    null_counts = df.isna().sum()                             # canonical
    non_null_counts = len(df) - null_counts
    # Raw missingness (for plots)
    if df_raw is not None:
        null_counts_raw = df_raw.isna().sum()
        non_null_counts_raw = len(df_raw) - null_counts_raw
    else:
        null_counts_raw = null_counts
        non_null_counts_raw = non_null_counts
    # nunique is expensive; do it once
    unique_counts = df.nunique(dropna=True)                   # up to 1 pass/col (fast in C++/Arrow)
    dtypes = df.dtypes.astype(str)

    # Precompute unique percentages only from the precomputed unique_counts
    unique_pct = (unique_counts / len(df)) * 100.0
    null_pct = (null_counts / len(df)) * 100.0

    # Column kinds (cheap: name + dtype only; no per-col nunique scans)
    business_kinds = {c: infer_column_kind(c, df[c].dtype) for c in df.columns}

    # Make small, safe head previews for each column (cheap)
    samples = {c: get_sample_values(df[c], n=5) for c in df.columns}

    # Build overview table (13 cols → trivial loop)
    overview_df = pd.DataFrame({
        "column": df.columns,
        "dtype": [dtypes[c] for c in df.columns],
        "business_context": [business_kinds[c] for c in df.columns],
        "total_count": int(len(df)),
        "non_null_count": [int(non_null_counts[c]) for c in df.columns],
        "null_count": [int(null_counts[c]) for c in df.columns],
        "null_percentage": [f"{null_pct[c]:.1f}%" for c in df.columns],
        "unique_count": [int(unique_counts[c]) for c in df.columns],
        "unique_percentage": [f"{unique_pct[c]:.1f}%" for c in df.columns],
        "sample_values": [samples[c] for c in df.columns],
    })

    # -------- Duplicate analysis (hash-based; memory-friendly) ------------
    # Full-row duplication check on 24M rows can explode memory if you build a giant boolean mask.
    # Hash rows instead; collisions are astronomically unlikely with 64-bit hashes.
    from pandas.util import hash_pandas_object
    row_hash = hash_pandas_object(df, index=False)
    dup_mask = row_hash.duplicated(keep="first")
    total_duplicates = int(dup_mask.sum())
    duplicate_info = {
        "total_duplicates": total_duplicates,
        "duplicate_percentage": f"{(total_duplicates / len(df)) * 100:.2f}%",
        "unique_rows": int(len(df) - total_duplicates),
    }

    # -------- Summaries ----------------------------------------------------
    def count_where(pred):
        return int(np.count_nonzero(pred))

    data_quality = {
        "complete_columns": count_where(null_pct.values == 0.0),
        "high_quality_columns": count_where(null_pct.values < 5.0),
        "sparse_columns": count_where(null_pct.values > 50.0),
        "high_cardinality_columns": count_where(unique_pct.values > 50.0),
    }

    business_summary = {
        "infrastructure_columns": sum(1 for v in business_kinds.values() if v == "infrastructure_identifier"),
        "geographic_columns": sum(1 for v in business_kinds.values() if v == "geographic_identifier"),
        "volume_columns": sum(1 for v in business_kinds.values() if v == "volume_measure"),
        "temporal_columns": sum(1 for v in business_kinds.values() if v == "operational_datetime"),
        "categorical_columns": sum(1 for v in business_kinds.values() if v in {"business_category","flow_direction"}),
    }

    # -------- Save tabular results ----------------------------------------
    print(f"\n💾 Saving results → {OUTPUT_DIR}")
    overview_df.to_csv(OUTPUT_DIR / "dataset_overview.csv", index=False)
    # XLSX writing is tiny (13 rows); OK to keep.
    overview_df.to_excel(OUTPUT_DIR / "dataset_overview.xlsx", index=False)

    metadata = {
        "analysis_timestamp": datetime.now().isoformat(),
        "phase": "1.1 - Dataset Overview (HP)",
        "basic_info": basic_info,
        "duplicate_info": duplicate_info,
        "data_quality": data_quality,
        "business_summary": business_summary,
    }
    (OUTPUT_DIR / "metadata.json").write_text(json.dumps(metadata, indent=2))

    # -------- Visualizations (downsampled) --------------------------------
    print("📊 Creating visualizations…")
    # Downsample deterministically for speed and stability
    viz = df.iloc[::VIZ_STRIDE]
    if len(viz) > VIZ_MAX_ROWS:
        step = max(1, len(viz) // VIZ_MAX_ROWS)
        viz = viz.iloc[::step]
    print(f"   Visualization sample: {len(viz):,} rows (stride={VIZ_STRIDE})")

    # Missingness heatmap via imshow (use RAW if available)
    viz_src = df_raw if df_raw is not None else df
    viz = viz_src.iloc[::VIZ_STRIDE]
    if len(viz) > VIZ_MAX_ROWS:
        step = max(1, len(viz) // VIZ_MAX_ROWS)
        viz = viz.iloc[::step]
    miss = viz.isna().to_numpy(dtype=np.float32)  # 1 for NaN, 0 for not
    plt.figure(figsize=(16, 9))
    plt.imshow(miss.T, aspect="auto", interpolation="nearest", cmap="viridis_r")
    plt.title("Missing Data Pattern (Downsampled)")
    plt.xlabel("Records (downsampled)")
    plt.yticks(range(len(viz.columns)), viz.columns)
    plt.colorbar(label="Missingness")
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "missing_data_heatmap.png", bbox_inches="tight")  # raw-focused
    plt.close()
    print("   ✅ missing_data_heatmap.png")

    # Completeness by column
    # Completeness from RAW to reflect pre-imputation missingness if available
    completeness = (non_null_counts_raw / (len(df_raw) if df_raw is not None else len(df)) * 100).sort_values(ascending=False)
    plt.figure(figsize=(16, 9))
    bars = plt.bar(range(len(completeness)), completeness.values, alpha=0.9)
    plt.title("Data Completeness by Column")
    plt.xlabel("Columns")
    plt.ylabel("Completeness (%)")
    plt.xticks(range(len(completeness)), completeness.index, rotation=75, ha="right")
    plt.ylim(0, 105)
    for i, bar in enumerate(bars):
        h = bar.get_height()
        if h >= 95:
            plt.text(bar.get_x() + bar.get_width()/2., h - 4, f"{h:.0f}%", ha="center", va="top", color="white", fontsize=10)
        else:
            plt.text(bar.get_x() + bar.get_width()/2., h + 1, f"{h:.0f}%", ha="center", va="bottom", fontsize=10)
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "data_completeness.png", bbox_inches="tight")  # raw-focused
    plt.close()
    print("   ✅ data_completeness.png")

    # # Also save canonical-only variants for comparison
    # completeness_canon = (non_null_counts / len(df) * 100).sort_values(ascending=False)
    # plt.figure(figsize=(16, 9))
    # _ = plt.bar(range(len(completeness_canon)), completeness_canon.values, alpha=0.9)
    # plt.title("Data Completeness by Column (Canonical)")
    # plt.xlabel("Columns")
    # plt.ylabel("Completeness (%)")
    # plt.xticks(range(len(completeness_canon)), completeness_canon.index, rotation=75, ha="right")
    # plt.ylim(0, 105)
    # plt.tight_layout()
    # plt.savefig(OUTPUT_DIR / "data_completeness_canonical.png", bbox_inches="tight")
    # plt.close()

    # Unique counts by column (log-safe)
    ucounts = unique_counts.sort_values(ascending=False)
    # Exclude scheduled_quantity from unique counts visualization
    ucounts = ucounts.drop(labels=[c for c in ucounts.index if c == "scheduled_quantity"], errors="ignore")

    # Group columns
    entity_cols = [c for c in ucounts.index if c in {"pipeline_name","connecting_pipeline","connecting_entity","loc_name",
                                                    "er_pipeline_name_canonical","er_connecting_pipeline_canonical",
                                                    "er_connecting_entity_canonical","er_loc_name_canonical"}]
    other_cols = [c for c in ucounts.index if c not in set(entity_cols)]

    import math
    fig, axes = plt.subplots(2, 1, figsize=(16, 12), sharey=False)

    # Subplot 1: entity columns
    sub1 = ucounts[entity_cols] if entity_cols else ucounts.iloc[0:0]
    axes[0].bar(range(len(sub1)), sub1.values, alpha=0.9, color="#1f77b4")
    axes[0].set_title("Unique Value Counts — Entity Columns")
    axes[0].set_xlabel("Columns")
    axes[0].set_ylabel("Unique Values")
    axes[0].set_xticks(range(len(sub1)))
    axes[0].set_xticklabels(sub1.index, rotation=90, ha="center")
    if len(sub1) > 0 and (sub1 > 0).all():
        axes[0].set_yscale("log")

    # Labels
    for i, h in enumerate(sub1.values):
        label = f"{int(h/1_000)}K" if h >= 1_000 else f"{int(h)}"
        y = h * 1.05 if h > 0 else 1.0
        axes[0].text(i, y, label, ha="center", va="bottom", fontsize=9, rotation=90)

    # Subplot 2: other columns
    sub2 = ucounts[other_cols] if other_cols else ucounts.iloc[0:0]
    axes[1].bar(range(len(sub2)), sub2.values, alpha=0.9, color="#2ca02c")
    axes[1].set_title("Unique Value Counts — Other Columns")
    axes[1].set_xlabel("Columns")
    axes[1].set_ylabel("Unique Values")
    axes[1].set_xticks(range(len(sub2)))
    axes[1].set_xticklabels(sub2.index, rotation=90, ha="center")
    if len(sub2) > 0 and (sub2 > 0).all():
        axes[1].set_yscale("log")

    for i, h in enumerate(sub2.values):
        label = f"{int(h/1_000)}K" if h >= 1_000 else f"{int(h)}"
        y = h * 1.05 if h > 0 else 1.0
        axes[1].text(i, y, label, ha="center", va="bottom", fontsize=9, rotation=90)

    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "unique_value_counts.png", bbox_inches="tight")
    plt.close()
    print("   ✅ unique_value_counts.png")

    # Business context distribution
    bc = pd.Series(business_kinds).value_counts()
    plt.figure(figsize=(12, 8))
    wedges, texts, autotexts = plt.pie(
        bc.values,
        labels=bc.index,
        autopct="%1.0f%%",
        startangle=90
    )
    for at in autotexts:
        at.set_color("white"); at.set_fontweight("bold"); at.set_fontsize(11)
    for t in texts:
        t.set_fontsize(12)
    plt.title("Column Distribution by Business Context")
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "business_context_distribution.png", bbox_inches="tight")
    plt.close()
    print("   ✅ business_context_distribution.png")

    # -------- Markdown Summary (small loop; 13 rows) ----------------------
    summary = [
        f"# Phase 1.1: Dataset Overview Results",
        f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
        "",
        "## Executive Summary",
        f"The dataset contains {basic_info['total_rows']:,} records across {basic_info['total_columns']} analytical columns.",
        "",
        "## Dataset Characteristics",
        f"- **Memory Footprint**: {basic_info['memory_usage_human']}",
        f"- **Excluded Columns**: {', '.join(basic_info['excluded_columns'])}",
        "",
        "### Data Quality",
        f"- **Complete Columns**: {data_quality['complete_columns']}/{basic_info['total_columns']}",
        f"- **High Quality Columns (<5% missing)**: {data_quality['high_quality_columns']}/{basic_info['total_columns']}",
        f"- **Sparse Columns (>50% missing)**: {data_quality['sparse_columns']}/{basic_info['total_columns']}",
        f"- **High Cardinality Columns (>50% unique)**: {data_quality['high_cardinality_columns']}/{basic_info['total_columns']}",
        "",
        "### Duplicates",
        f"- **Total Duplicates**: {duplicate_info['total_duplicates']:,} ({duplicate_info['duplicate_percentage']})",
        f"- **Unique Rows**: {duplicate_info['unique_rows']:,}",
        "",
        "### Business Context Distribution",
        f"- **Infrastructure**: {business_summary['infrastructure_columns']}",
        f"- **Geographic**: {business_summary['geographic_columns']}",
        f"- **Volume**: {business_summary['volume_columns']}",
        f"- **Temporal**: {business_summary['temporal_columns']}",
        f"- **Categorical**: {business_summary['categorical_columns']}",
        "",
        "## Column-by-Column",
    ]
    for _, r in overview_df.iterrows():
        completeness_pct = 100.0 - float(r["null_percentage"].rstrip("%"))
        summary += [
            f"### {r['column']}",
            f"- **Type**: {r['dtype']} ({r['business_context']})",
            f"- **Completeness**: {int(r['non_null_count']):,}/{int(r['total_count']):,} ({completeness_pct:.1f}% complete)",
            f"- **Uniqueness**: {int(r['unique_count']):,} ({r['unique_percentage']})",
            f"- **Sample Values**: {r['sample_values']}",
            ""
        ]
    (OUTPUT_DIR / "analysis_summary.md").write_text("\n".join(summary))

    # -------- Console summary --------------------------------------------
    print("\n" + "="*70)
    print("📊 PHASE 1.1 ANALYSIS COMPLETE")
    print("="*70)
    print(f"✅ Dataset: {basic_info['total_rows']:,} rows × {basic_info['total_columns']} cols")
    print(f"✅ Memory: {basic_info['memory_usage_human']}")
    print(f"✅ Duplicates: {duplicate_info['total_duplicates']:,} ({duplicate_info['duplicate_percentage']})")
    print(f"✅ Results saved → {OUTPUT_DIR}")
    print("   - dataset_overview.csv / .xlsx")
    print("   - metadata.json")
    print("   - analysis_summary.md")
    print("   - missing_data_heatmap.png")
    print("   - data_completeness.png")
    print("   - unique_value_counts.png")
    print("   - business_context_distribution.png")

    return overview_df, metadata

if __name__ == "__main__":
    overview_df, metadata = analyze_dataset_overview()
