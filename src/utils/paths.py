from __future__ import annotations

"""
Runtime-safe repository root detection and standard paths.

Avoids brittle "parents[n]" usage. Works when invoked via module, script, or tests.
"""

import os
from pathlib import Path


def find_repo_root(start: Path | None = None) -> Path:
    """Find the repository root by walking up until a sentinel is found.

    Sentinel files/dirs: .git, pyproject.toml, requirements.txt (root), src/
    """
    current = (start or Path(__file__)).resolve()
    # if file, go to parent
    if current.is_file():
        current = current.parent
    for parent in [current, *current.parents]:
        if (parent / ".git").exists() or (parent / "pyproject.toml").exists():
            return parent
        if (parent / "src").exists() and (parent / "requirements.txt").exists():
            return parent
    # Fallback to cwd
    return Path.cwd()


def get_repo_root() -> Path:
    # Allow override via environment for advanced deployments
    env = os.getenv("PROJECT_ROOT") or os.getenv("REPO_ROOT") or os.getenv("ROOT_PATH")
    if env:
        p = Path(env).resolve()
        if p.exists():
            return p
    return find_repo_root()


# Common paths (helpers)
def results_dir() -> Path:
    return get_repo_root() / "results"


def config_dir() -> Path:
    return get_repo_root() / "config"


def src_dir() -> Path:
    return get_repo_root() / "src"



def data_transformed_dir() -> Path:
    dir_ = (get_repo_root() / "data_transformed")
    dir_.mkdir(parents=True, exist_ok=True)
    return dir_

def get_canonical_data_file() -> Path:
    """Return canonical dataset if present, else error.

    Uses repo-safe path discovery via shared.paths.
    """
    canonical = data_transformed_dir() / "canonical_dataset.parquet"
    if canonical.exists():
        return canonical
    else:
        raise FileNotFoundError("Canonical dataset not found!")


def get_raw_data_file() -> Path:
    """Return canonical dataset if present, else raw pipeline parquet.

    Uses repo-safe path discovery via shared.paths.
    """
    raw_data = get_repo_root() / "data" / "pipeline_data.parquet"
    if raw_data.exists():
        return raw_data
    else:
        raise FileNotFoundError("Raw data not found!")


def eda_output_dir(phase_slug: str) -> Path:
    """Return (and create) the EDA output directory under results/eda.

    Example: "results/eda/phase2-2_geographic_distribution"
    """
    out =(results_dir() / "eda")
    out.mkdir(parents=True, exist_ok=True)
    out = out / phase_slug
    out.mkdir(parents=True, exist_ok=True)
    return out

def temporal_analysis_output_dir() -> Path:
    """Return (and create) the temporal_analysis output directory under results/temporal_analysis.
    """
    out = results_dir() / "temporal_analysis"
    out.mkdir(parents=True, exist_ok=True)
    return out

def anomaly_detection_output_dir() -> Path:
    """Return (and create) the anomaly_detection output directory under results/anomaly_detection.
    """
    out = results_dir() / "anomaly_detection"
    out.mkdir(parents=True, exist_ok=True)
    return out

def news_search_output_dir() -> Path:
    """Return (and create) the news_search output directory under results/news_search.
    """
    out = results_dir() / "news_search"
    out.mkdir(parents=True, exist_ok=True)
    return out

def keep_dir() -> Path:
    """Return KEEP directory for essential pre-computed data."""
    return get_repo_root() / "KEEP"