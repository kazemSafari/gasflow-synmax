#!/usr/bin/env python3
from __future__ import annotations

"""
SHAP-based explanation of clustering via a surrogate RandomForest classifier.

Independent module. Inputs `results/clustering/pipeline_profiles_labeled.csv`.
Outputs SHAP plots under `results/clustering/`.
"""

from pathlib import Path
import argparse
from typing import Tuple

import numpy as np
import pandas as pd
from loguru import logger
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from src.utils.paths import results_dir


FEATURES = [
    'log_signed_mean',
    'log_signed_std',
    'signed_volatility',
    'flow_direction_bias',
    'log_unsigned_total',
]


def clustering_results_path() -> Path:
    return results_dir() / "clustering" / "pipeline_profiles_labeled.csv"


def output_dir() -> Path:
    out = results_dir() / "clustering"
    out.mkdir(parents=True, exist_ok=True)
    return out


def load_labeled_profiles(path: Path | None = None) -> pd.DataFrame:
    p = path or clustering_results_path()
    if not p.exists():
        raise FileNotFoundError(f"Missing labeled profiles CSV at {p}")
    df = pd.read_csv(p)
    if 'cluster' not in df.columns:
        raise ValueError("Input CSV must have a 'cluster' column")
    return df


def prepare_train_test(df: pd.DataFrame, test_size: float = 0.3, seed: int = 42) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, StandardScaler]:
    X = df.loc[:, FEATURES].astype(float).values
    y = df['cluster'].astype(int).values
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=seed, stratify=y
    )
    scaler = StandardScaler()
    X_train_s = scaler.fit_transform(X_train)
    X_test_s = scaler.transform(X_test)
    return X_train_s, X_test_s, y_train, y_test, scaler


def train_surrogate_rf(X_train: np.ndarray, y_train: np.ndarray, seed: int = 42) -> RandomForestClassifier:
    rf = RandomForestClassifier(
        n_estimators=300,
        max_depth=None,
        class_weight='balanced',
        random_state=seed,
        n_jobs=-1,
    )
    rf.fit(X_train, y_train)
    return rf


def evaluate_model(rf: RandomForestClassifier, X_test: np.ndarray, y_test: np.ndarray) -> str:
    y_pred = rf.predict(X_test)
    report = classification_report(y_test, y_pred, digits=3)
    logger.info("Surrogate RF test report:\n{}", report)
    return report


def _fix_shap_orientation(shap_values, n_samples: int, n_features: int):
    """Ensure each class array is (n_samples, n_features)."""
    fixed = []
    for sv in shap_values:
        if isinstance(sv, np.ndarray) and sv.ndim == 2:
            if sv.shape[0] == n_features and sv.shape[1] == n_samples:
                fixed.append(sv.T)
            else:
                fixed.append(sv)
        else:
            fixed.append(sv)
    return fixed


# def plot_shap_summaries(rf: RandomForestClassifier, X_sample: np.ndarray, feature_names: list[str], out_dir: Path) -> None:
#     """DISABLED - User doesn't want shap_summary_bar.png generated"""
#     import shap
#     explainer = shap.TreeExplainer(rf)
#     shap_values = explainer.shap_values(X_sample)
#     # Aggregate multiclass SHAP values to a single (n_samples, n_features) matrix
#     if isinstance(shap_values, list):
#         shap_values = _fix_shap_orientation(shap_values, n_samples=X_sample.shape[0], n_features=X_sample.shape[1])
#         shap_values = np.mean(np.stack(shap_values, axis=0), axis=0)
#     # Only keep the bar plot - removed global beeswarm/violin
#     X_df = pd.DataFrame(X_sample, columns=feature_names)
#
#     _ = plt.figure(figsize=(36, 24), dpi=160)
#     shap.summary_plot(shap_values, X_df, plot_type='bar', show=False, plot_size=(32, 22), max_display=len(feature_names))
#     ax = plt.gca()
#     ax.set_xlabel('Mean |SHAP value| (global importance)', fontsize=32)
#     ax.set_ylabel('Features', fontsize=32)
#     ax.tick_params(axis='both', labelsize=28, width=1.5)
#     for spine in ax.spines.values():
#         spine.set_linewidth(1.5)
#     plt.title('Global SHAP Summary (Bar) — Surrogate RF for Cluster Labels', fontsize=36, pad=16)
#     plt.tight_layout(rect=(0, 0, 1, 0.98))
#     plt.savefig(out_dir / 'shap_summary_bar.png', bbox_inches='tight', pad_inches=0.5)
#     plt.close()


def plot_cluster_violin_plots(rf: RandomForestClassifier, X_sample: np.ndarray, y_sample: np.ndarray, feature_names: list[str], out_dir: Path) -> None:
    """Create 3 separate matplotlib violin plots - one per cluster."""
    import shap
    explainer = shap.TreeExplainer(rf)
    shap_values = explainer.shap_values(X_sample)
    shap_values = _fix_shap_orientation(shap_values, n_samples=X_sample.shape[0], n_features=X_sample.shape[1])
    classes = np.unique(y_sample)
    # Use consistent colors across all clustering plots
    cluster_colors = ['black', 'red', 'blue', 'green', 'orange', 'purple']
    
    for i, cls in enumerate(classes):
        # Get SHAP values for this class - use index i, not cls value
        cls_shap = shap_values[i]  # shape: (n_samples, n_features)
        
        # Create matplotlib violin plot
        fig, ax = plt.subplots(figsize=(36, 24), dpi=160)
        
        # Create violin plot for each feature
        n_features = min(len(feature_names), cls_shap.shape[1])
        positions = range(n_features)
        violin_data = [cls_shap[:, j] for j in range(n_features)]
        
        parts = ax.violinplot(violin_data, positions=positions, widths=0.7, 
        showmeans=True, showmedians=True)
        
        # Style the violins with cluster-specific color
        cluster_color = cluster_colors[int(cls) % len(cluster_colors)]
        for pc in parts['bodies']:
            pc.set_facecolor(cluster_color)
            pc.set_alpha(0.7)
        
        # Set labels and formatting
        ax.set_xticks(positions)
        ax.set_xticklabels(feature_names[:n_features], rotation=45, ha='right', fontsize=28)
        ax.set_ylabel('SHAP value (impact on model output)', fontsize=32)
        ax.set_title(f'SHAP Value Distribution — C{int(cls)+1}', fontsize=36, pad=16)
        ax.tick_params(axis='both', labelsize=28, width=1.5)
        ax.grid(True, alpha=0.3)
        
        # Style spines
        for spine in ax.spines.values():
            spine.set_linewidth(1.5)
        
        plt.tight_layout(rect=(0, 0, 1, 0.98))
        plt.savefig(out_dir / f'cluster_{int(cls)+1}_violin.png', bbox_inches='tight', pad_inches=0.5)
        plt.close()


def run(path: Path | None = None, test_size: float = 0.3, seed: int = 42, sample_n: int | None = None, per_class_beeswarm: bool = False) -> None:
    out = output_dir()
    df = load_labeled_profiles(path)
    X_train, X_test, y_train, y_test, scaler = prepare_train_test(df, test_size=test_size, seed=seed)
    rf = train_surrogate_rf(X_train, y_train, seed=seed)
    _ = evaluate_model(rf, X_test, y_test)

    # build a representative sample from full data for SHAP plotting
    X_all = scaler.transform(df.loc[:, FEATURES].astype(float).values)
    y_all = df['cluster'].astype(int).values
    if sample_n is not None and sample_n < len(X_all):
        rng = np.random.default_rng(seed)
        idx = rng.choice(len(X_all), size=sample_n, replace=False)
        X_use, y_use = X_all[idx], y_all[idx]
    else:
        X_use, y_use = X_all, y_all

    # plot_shap_summaries(rf, X_use, FEATURES, out)  # Disabled - user doesn't want shap_summary_bar.png
    if per_class_beeswarm:
        try:
            plot_cluster_violin_plots(rf, X_use, y_use, FEATURES, out)
        except Exception as e:
            logger.warning("Per-class SHAP violin plots skipped due to: {}", e)
    logger.info("SHAP explanations saved to {}", out)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="SHAP explanations for clustering via surrogate RF")
    p.add_argument('--input', type=str, default=None, help='Optional path to pipeline_profiles_labeled.csv')
    p.add_argument('--test-size', type=float, default=0.3)
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--sample-n', type=int, default=None, help='Optional sample size for faster SHAP plotting')
    p.add_argument('--per-class-beeswarm', action='store_true', help='Also plot per-class beeswarm (may be brittle across SHAP versions)')
    return p.parse_args()


def main() -> None:
    args = parse_args()
    run(path=Path(args.input) if args.input else None, test_size=args.test_size, seed=args.seed, sample_n=args.sample_n, per_class_beeswarm=args.per_class_beeswarm)


if __name__ == '__main__':
    main()


