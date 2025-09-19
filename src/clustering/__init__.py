from __future__ import annotations

"""
Clustering utilities and visualizations for canonical pipeline data.

This package provides feature engineering, FAISS-powered clustering runners,
and visualization helpers. Functions mirror legacy names used by
`src.anomaly_detection.analyzer` while adding new capabilities.
"""

from .visualizations import (
    pca_plot_improved,
    company_labeled_radar_chart,
    pipeline_groups_log,
    clustering_summary,
)

# Dashboard imports removed to avoid circular dependency
# Import directly: from clustering.dashboard import ClusteringDashboard, create_dashboard_app

__all__ = [
    "pca_plot_improved",
    "company_labeled_radar_chart", 
    "pipeline_groups_log",
    "clustering_summary",
]


