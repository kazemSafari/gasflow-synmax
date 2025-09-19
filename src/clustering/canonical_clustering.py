#!/usr/bin/env python3
from __future__ import annotations

"""
Canonical pipeline clustering using FAISS KMeans.

Steps:
 1) Load canonical parquet via utils.paths
 2) Build daily netflow and per-pipeline feature matrix (log metrics)
 3) Standardize features and run FAISS KMeans for K in [2..max_k]
 4) Save elbow+silhouette, pick K (or allow override), fit final model
 5) Export PCA plot, radar chart, group time-series, cluster CSVs
 6) Save all outputs under results/clustering
"""

from pathlib import Path
import argparse
from typing import Tuple, Dict

import numpy as np
import pandas as pd
from loguru import logger
from sklearn.preprocessing import StandardScaler

from src.utils.paths import get_canonical_data_file, results_dir
from src.clustering.features import compute_pipeline_daily, build_pipeline_profiles
from src.clustering.visualizations import (
    pca_plot_improved,
    company_labeled_radar_chart,
    pipeline_groups_log,
    clustering_summary,
    plot_elbow_and_silhouette,
)


def output_dir() -> Path:
    out = results_dir() / "clustering"
    out.mkdir(parents=True, exist_ok=True)
    return out


def faiss_kmeans_fit_predict(X: np.ndarray, k: int, n_iter: int = 20, seed: int = 42) -> Tuple[np.ndarray, np.ndarray]:
    """Run FAISS KMeans and return (labels, centers)."""
    import faiss  # lazy import to ensure dependency only when used
    d = X.shape[1]
    kmeans = faiss.Kmeans(d=d, k=k, niter=n_iter, verbose=False, seed=seed)
    kmeans.train(X.astype(np.float32))
    centers = kmeans.centroids.copy()
    index = faiss.IndexFlatL2(d)
    index.add(centers)
    distances, labels = index.search(X.astype(np.float32), 1)
    return labels.flatten().astype(int), centers


def auto_select_k(inertias: Dict[int, float]) -> int:
    """Simple knee heuristic: pick k with max drop ratio from k-1 to k over k to k+1."""
    ks = sorted(inertias.keys())
    if len(ks) < 3:
        return ks[-1]
    drops = []
    for i in range(1, len(ks)):
        k_prev, k_curr = ks[i-1], ks[i]
        drop = inertias[k_prev] - inertias[k_curr]
        drops.append((k_curr, drop))
    # choose k with largest absolute drop; cap to avoid choosing last trivially
    k_best = max(drops, key=lambda x: x[1])[0]
    return int(k_best)


def run(k: int | None, max_k: int, n_iter: int = 30) -> None:
    logger.info("Loading canonical dataset and constructing features...")
    df = pd.read_parquet(DATA_FILE)
    daily = compute_pipeline_daily(df)
    profiles = build_pipeline_profiles(daily)

    feats = [
        'log_signed_mean', 'log_signed_std', 'signed_volatility', 'flow_direction_bias', 'log_unsigned_total'
    ]
    scaler = StandardScaler()
    X = scaler.fit_transform(profiles[feats].values.astype(float))

    # Scan K for elbow/silhouette
    labels_by_k: Dict[int, np.ndarray] = {}
    centers_by_k: Dict[int, np.ndarray] = {}
    inertias: Dict[int, float] = {}
    for kk in range(2, max_k + 1):
        labels, centers = faiss_kmeans_fit_predict(X, k=kk, n_iter=n_iter)
        labels_by_k[kk] = labels
        centers_by_k[kk] = centers
        dists = ((X - centers[labels]) ** 2).sum(axis=1)
        inertias[kk] = float(dists.sum())

    out = output_dir()
    # Pre-calc selected K (for plotting vline and naming)
    auto_k = auto_select_k(inertias) if k is None else k
    plot_elbow_and_silhouette(X, labels_by_k, centers_by_k, out, selected_k=auto_k)

    if k is None:
        k = auto_k
    logger.info("Selected K={}, running final clustering...", k)
    final_labels, final_centers = faiss_kmeans_fit_predict(X, k=k, n_iter=n_iter)

    # Attach labels and export visuals/CSVs
    profiles_labeled = pd.DataFrame({**{c: profiles[c].values for c in profiles.columns}, "cluster": final_labels})

    # Build cluster names by top netflow company for legend alignment
    top_names = {}
    df_tmp = daily.groupby('pipeline_name')['signed_quantity'].sum().abs().sort_values(ascending=False)
    # For each cluster, pick top pipeline by absolute netflow among members
    for cid in range(k):
        members = profiles_labeled[profiles_labeled['cluster'] == cid]['pipeline_name']
        if len(members) == 0:
            continue
        order = df_tmp.loc[df_tmp.index.intersection(members)].sort_values(ascending=False)
        top_names[cid] = order.index[0] if len(order) else f"Cluster {cid+1}"

    # Visuals (keep legacy function outputs for analyzer compatibility as needed)
    pca_plot_improved(profiles, out, labels=final_labels, cluster_names=top_names)
    company_labeled_radar_chart(profiles_labeled, final_labels, out, cluster_names=top_names)
    pipeline_groups_log(daily, profiles, out)
    _ = clustering_summary(profiles_labeled, final_labels, out)

    # Save only labeled profiles CSV (primary artifact)
    profiles_labeled.to_csv(out / "pipeline_profiles_labeled.csv", index=False)
    logger.info("Clustering complete. Outputs saved to {}", out)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Canonical clustering (FAISS)")
    p.add_argument("--k", type=int, default=None, help="Number of clusters; if omitted, auto elbow selection")
    p.add_argument("--max-k", type=int, default=10, help="Max K to consider for elbow")
    p.add_argument("--n-iter", type=int, default=30, help="FAISS kmeans iterations")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    run(k=args.k, max_k=args.max_k, n_iter=args.n_iter)


if __name__ == "__main__":
    main()


