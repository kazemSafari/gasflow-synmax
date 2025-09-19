from __future__ import annotations

from pathlib import Path
from typing import Iterable, Tuple

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import silhouette_score
from loguru import logger


def _ensure_dir(out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)


def pca_plot_improved(pipeline_profiles: pd.DataFrame, out_dir: Path,
                      labels: np.ndarray | None = None,
                      cluster_names: dict[int, str] | None = None) -> np.ndarray:
    """
    PCA scatter with optional provided labels (from FAISS) and loading arrows.
    If labels is None, falls back to sklearn KMeans(n_clusters=5) for compatibility.
    Returns labels for legacy callers.
    """
    feats = [
        'log_signed_mean', 'log_signed_std', 'signed_volatility', 'flow_direction_bias', 'log_unsigned_total'
    ]
    features = pipeline_profiles.loc[:, feats].replace([np.inf, -np.inf], np.nan).fillna(0.0)
    features = np.clip(features, -1e6, 1e6)
    scaler = StandardScaler()
    X = scaler.fit_transform(features)

    # Use provided labels if present; else mimic legacy behavior with k=5
    if labels is None:
        from sklearn.cluster import KMeans
        kmeans = KMeans(n_clusters=5, random_state=42)
        labels = kmeans.fit_predict(X)

    pca = PCA(n_components=2, random_state=42)
    X_pca = pca.fit_transform(X)
    # Use view with new column via constructor
    df = pd.DataFrame({**{c: pipeline_profiles[c].values for c in pipeline_profiles.columns}, "cluster": labels})

    cluster_top: dict[int, str] = {}
    for cid in range(5):
        sub = df[df['cluster'] == cid]
        if not sub.empty:
            top = sub.loc[sub['log_unsigned_total'].idxmax(), 'pipeline_name']
            cluster_top[cid] = top[:25] + "..." if len(top) > 25 else top

    fig, ax = plt.subplots(figsize=(15, 10))
    colors = ['black', 'red', 'blue', 'green', 'orange', 'purple']
    k = int(np.unique(labels).size)
    for cid in range(k):
        mask = labels == cid
        label_txt = f'C{cid+1}: {cluster_top.get(cid, "N/A")}'
        if cluster_names and cid in cluster_names:
            label_txt = f'C{cid+1}: {cluster_names[cid]}'
        ax.scatter(X_pca[mask, 0], X_pca[mask, 1], c=colors[cid % len(colors)], alpha=0.7, s=60,
                   label=label_txt)

    load_scale = 3.0
    names = ['Log Net Flow', 'Log Volatility', 'Rel. Volatility', 'Direction Bias', 'Log Total Volume']
    for i, name in enumerate(names):
        ax.arrow(0, 0, pca.components_[0, i]*load_scale, pca.components_[1, i]*load_scale,
                 head_width=0.1, head_length=0.1, fc='red', ec='red', alpha=0.6)
        ax.text(pca.components_[0, i]*load_scale*1.15, pca.components_[1, i]*load_scale*1.15,
                name, fontsize=14, ha='center', va='center')

    ax.set_xlabel(f'PC1 ({pca.explained_variance_ratio_[0]:.1%})', fontsize=20)
    ax.set_ylabel(f'PC2 ({pca.explained_variance_ratio_[1]:.1%})', fontsize=20)
    ax.set_title('Pipeline Clustering - PCA (Log Features)', fontsize=24)
    ax.legend(bbox_to_anchor=(1.05, 1), loc='upper left', fontsize=18, frameon=True, framealpha=0.9)
    ax.tick_params(axis='both', labelsize=16)
    ax.grid(True, alpha=0.3)
    _ensure_dir(out_dir)
    plt.tight_layout()
    plt.savefig(out_dir / 'pca_plot_improved.png', bbox_inches='tight')
    plt.close()
    return labels


def company_labeled_radar_chart(pipeline_profiles: pd.DataFrame, labels: np.ndarray, out_dir: Path,
                                cluster_names: dict[int, str] | None = None) -> None:
    # construct labeled view without copying base columns
    labeled = pd.DataFrame({**{c: pipeline_profiles[c].values for c in pipeline_profiles.columns}, "cluster": labels})
    cluster_summary = labeled.groupby('cluster').agg({
        'log_signed_mean': 'mean',
        'log_signed_std': 'mean',
        'signed_volatility': 'mean',
        'flow_direction_bias': 'mean',
        'log_unsigned_total': 'mean'
    }).round(2)

    feats = ['log_signed_mean', 'log_signed_std', 'signed_volatility', 'flow_direction_bias', 'log_unsigned_total']
    cluster_norm = cluster_summary.loc[:, feats]
    for f in feats:
        min_val = cluster_norm[f].min(); max_val = cluster_norm[f].max()
        cluster_norm[f] = 0.5 if max_val <= min_val else (cluster_norm[f] - min_val) / (max_val - min_val)

    angles = np.linspace(0, 2*np.pi, len(feats), endpoint=False)
    angles = np.concatenate((angles, [angles[0]]))
    fig, ax = plt.subplots(figsize=(12, 12), subplot_kw=dict(projection='polar'))
    colors = ['black', 'red', 'blue', 'green', 'orange', 'purple']
    for i, (cid, row) in enumerate(cluster_norm.iterrows()):
        vals = row.values.tolist(); vals += [vals[0]]
        label_txt = f'Cluster {i+1}'
        if cluster_names and cid in cluster_names:
            label_txt = f'Cluster {i+1}: {cluster_names[cid]}'
        ax.plot(angles, vals, 'o-', linewidth=3, label=label_txt, color=colors[i % len(colors)])
        ax.fill(angles, vals, alpha=0.15, color=colors[i % len(colors)])
    labels_txt = [
        'Log Net Flow\n(Supply vs Delivery)',
        'Log Volatility\n(Day-to-Day Variation)',
        'Relative Volatility\n(Normalized Variation)',
        'Direction Bias\n(Flow Consistency)',
        'Log Total Volume\n(Pipeline Importance)'
    ]
    ax.set_xticks(angles[:-1]); ax.set_xticklabels(labels_txt, fontsize=16)
    ax.set_ylim(0, 1); ax.set_yticks([0.2, 0.4, 0.6, 0.8, 1.0])
    ax.set_yticklabels(['Low', 'Below Avg', 'Average', 'Above Avg', 'High'], fontsize=14)
    ax.set_title('Pipeline Company Behavioral Profiles (Log Features)', fontsize=22, fontweight='bold', pad=30)
    ax.legend(loc='upper right', bbox_to_anchor=(1.3, 1.0), fontsize=18, frameon=True, framealpha=0.9)
    ax.grid(True)
    _ensure_dir(out_dir)
    plt.tight_layout()
    plt.savefig(out_dir / 'company_labeled_radar_chart.png', bbox_inches='tight')
    plt.close()


def pipeline_groups_log(pipeline_daily: pd.DataFrame, pipeline_profiles: pd.DataFrame, out_dir: Path) -> None:
    receipt = pipeline_daily[pipeline_daily['signed_quantity'] > 0].groupby('pipeline_name')['signed_quantity'].sum().abs()
    delivery = pipeline_daily[pipeline_daily['signed_quantity'] < 0].groupby('pipeline_name')['signed_quantity'].sum().abs()
    netflow = pipeline_daily.groupby('pipeline_name')['signed_quantity'].sum().abs()
    groups = {
        'Top 5 Netflow': (netflow.nlargest(5).index.tolist(), 'Highest Total Net Flow'),
        'Top 5 Receipt': (receipt.nlargest(5).index.tolist(), 'Highest Receipt Volume'),
        'Top 5 Delivery': (delivery.nlargest(5).index.tolist(), 'Highest Delivery Volume'),
    }
    # Build a consistent color map across union of pipelines in all groups
    all_pipes = []
    for lst, _ in groups.values():
        all_pipes.extend(lst)
    unique_pipes = list(dict.fromkeys(all_pipes))
    # Use the comprehensive color palette provided by user
    base_colors = [
        "black", "gray", "blue", "green", "yellow", "orange", "purple",
        "red", "brown", "pink", "cyan", "limegreen", "forestgreen",
        "royalblue", "crimson"
    ]
    color_map = {p: base_colors[i % len(base_colors)] for i, p in enumerate(unique_pipes)}

    for group_name, (pipelines, desc) in groups.items():
        fig, ax = plt.subplots(figsize=(20, 12))
        for pipeline in pipelines:
            sub = pipeline_daily[pipeline_daily['pipeline_name'] == pipeline]
            if not sub.empty:
                avg = pipeline_profiles[pipeline_profiles['pipeline_name'] == pipeline]['log_signed_mean'].iloc[0]
                ax.plot(sub['eff_gas_day'], sub['log_signed_quantity'], color=color_map[pipeline], linewidth=2.5, alpha=0.9,
                        label=f'{pipeline} ({avg:.1f} log units)')
        ax.set_title(f'{group_name} Pipelines ({desc})\nLog-Normalized Net Flow vs Date', fontsize=24, fontweight='bold')
        ax.set_xlabel('Date', fontsize=20); ax.set_ylabel('Log Net Flow', fontsize=20)
        leg = ax.legend(bbox_to_anchor=(1.02, 1), loc='upper left', fontsize=18, frameon=True, framealpha=0.9)
        leg.get_frame().set_linewidth(1.5)
        ax.grid(True, alpha=0.3); ax.axhline(y=0, color='black', linestyle='--', alpha=0.5)
        for label in ax.get_xticklabels() + ax.get_yticklabels():
            label.set_fontsize(16)
        _ensure_dir(out_dir)
        plt.tight_layout()
        plt.savefig(out_dir / f'pipeline_group_{group_name.lower().replace(" ", "_")}_log.png', bbox_inches='tight')
        plt.close()


def clustering_summary(pipeline_profiles: pd.DataFrame, labels: np.ndarray, out_dir: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Compute clustering summary DataFrames and return them without saving.

    Returns:
        (df_labeled, summary_by_cluster)
    """
    df = pd.DataFrame({**{c: pipeline_profiles[c].values for c in pipeline_profiles.columns}, 'cluster': labels})
    summary = df.groupby('cluster').agg({
        'pipeline_name': 'count',
        'log_signed_mean': 'mean',
        'log_signed_std': 'mean',
        'signed_volatility': 'mean',
        'flow_direction_bias': 'mean',
        'log_unsigned_total': 'mean'
    }).round(2)
    return df, summary


def plot_elbow_and_silhouette(X: np.ndarray, labels_by_k: dict[int, np.ndarray], centers_by_k: dict[int, np.ndarray], out_dir: Path, selected_k: int | None = None) -> None:
    """
    Plot elbow (sum of squared distances to nearest center) and silhouette score vs K.
    """
    ks = sorted(labels_by_k.keys())
    inertias = []
    silhouettes = []

    for k in ks:
        labels = labels_by_k[k]
        centers = centers_by_k[k]
        # inertia-like metric: sum of squared distances to assigned center
        dists = ((X - centers[labels]) ** 2).sum(axis=1)
        inertias.append(float(dists.sum()))
        if len(np.unique(labels)) > 1 and len(labels) > len(np.unique(labels)):
            try:
                silhouettes.append(float(silhouette_score(X, labels)))
            except Exception:
                silhouettes.append(np.nan)
        else:
            silhouettes.append(np.nan)

    fig, ax1 = plt.subplots(figsize=(10, 6))
    ax1.plot(ks, inertias, 'o-', color='tab:blue')
    ax1.set_xlabel('K', fontsize=18)
    ax1.set_ylabel('Inertia (proxy)', color='tab:blue', fontsize=18)
    ax1.tick_params(axis='y', labelcolor='tab:blue', labelsize=14)
    ax1.tick_params(axis='x', labelsize=14)
    ax1.set_title('Elbow and Silhouette vs K', fontsize=22)

    ax2 = ax1.twinx()
    ax2.plot(ks, silhouettes, 's--', color='tab:orange')
    ax2.set_ylabel('Silhouette Score', color='tab:orange', fontsize=18)
    ax2.tick_params(axis='y', labelcolor='tab:orange', labelsize=14)

    if selected_k is not None and selected_k in ks:
        ax1.axvline(x=selected_k, color='red', linestyle='--', linewidth=2.0, alpha=0.9)
        ax2.axvline(x=selected_k, color='red', linestyle='--', linewidth=2.0, alpha=0.9)
    _ensure_dir(out_dir)
    plt.tight_layout()
    plt.savefig(out_dir / 'elbow_silhouette.png', bbox_inches='tight')
    plt.close()


    # removed: PCA per-cluster subplots (deemed not useful)


def export_nearest_centroid_distances(X: np.ndarray, labels: np.ndarray, centers: np.ndarray, pipeline_names: Iterable[str], out_dir: Path) -> None:
    """
    Export per-pipeline distance to its assigned centroid and second-nearest centroid.
    """
    centers_arr = centers[labels]
    d1 = ((X - centers_arr) ** 2).sum(axis=1) ** 0.5
    # second nearest: compute all distances and pick 2nd min
    all_d = ((X[:, None, :] - centers[None, :, :]) ** 2).sum(axis=2) ** 0.5
    second = np.partition(all_d, kth=1, axis=1)[:, 1]
    df = pd.DataFrame({
        'pipeline_name': list(pipeline_names),
        'cluster': labels,
        'dist_to_centroid': d1,
        'dist_to_second': second,
        'margin': second - d1,
    })
    _ensure_dir(out_dir)
    df.to_csv(out_dir / 'pipeline_centroid_distances.csv', index=False)


