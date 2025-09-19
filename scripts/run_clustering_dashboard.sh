#!/usr/bin/env bash

# 🧘‍♀️ Pipeline Clustering Analysis Dashboard Runner
#
# Launches the interactive Dash dashboard for clustering analysis visualization.
# Displays static clustering plots and interactive netflow curves by cluster.
#
# Usage:
#   ./scripts/run_clustering_dashboard.sh
#
# Requirements:
#   - Clustering analysis results in results/clustering/
#   - Canonical dataset in data_transformed/canonical_dataset.parquet
#   - Python environment with dash, plotly, pandas dependencies

set -euo pipefail

# Get repo root and set up environment
REPO_ROOT="$(git rev-parse --show-toplevel 2>/dev/null || dirname "$(readlink -f "$0")")/.."
cd "$REPO_ROOT"

# Load API keys if available (required for some dependencies)
[ -f api_keys.env ] && source api_keys.env

echo "🧘‍♀️ Starting Pipeline Clustering Dashboard..."
echo "📁 Repository: $REPO_ROOT"

# Check for required files
CLUSTERING_DIR="$REPO_ROOT/results/clustering"
CANONICAL_DATA="$REPO_ROOT/data_transformed/canonical_dataset.parquet"

if [ ! -d "$CLUSTERING_DIR" ]; then
    echo "❌ Error: Clustering results directory not found: $CLUSTERING_DIR"
    echo "   Run clustering analysis first: python -m src.clustering.canonical_clustering"
    exit 1
fi

if [ ! -f "$CANONICAL_DATA" ]; then
    echo "❌ Error: Canonical dataset not found: $CANONICAL_DATA"
    echo "   Run data preprocessing first to generate canonical dataset"
    exit 1
fi

# Check for required result files
REQUIRED_FILES=(
    "pipeline_profiles_labeled.csv"
    "elbow_silhouette.png"
    "pca_plot_improved.png" 
    "company_labeled_radar_chart.png"
    "cluster_1_violin.png"
    "cluster_2_violin.png"
    "cluster_3_violin.png"
)

echo "📋 Checking required clustering result files..."
MISSING_FILES=()
for file in "${REQUIRED_FILES[@]}"; do
    if [ ! -f "$CLUSTERING_DIR/$file" ]; then
        MISSING_FILES+=("$file")
    fi
done

if [ ${#MISSING_FILES[@]} -gt 0 ]; then
    echo "❌ Error: Missing required clustering result files:"
    printf '   - %s\n' "${MISSING_FILES[@]}"
    echo ""
    echo "   Run clustering analysis first:"
    echo "   python -m src.clustering.canonical_clustering"
    echo "   python -m src.clustering.shap_explainer  # for violin plots"
    exit 1
fi

echo "✓ All required files found"

# Activate conda environment if specified
if [ "${CONDA_DEFAULT_ENV:-}" != "synmax-data-agent-cpu" ]; then
    echo "🐍 Activating conda environment: synmax-data-agent-cpu"
    eval "$(conda shell.bash hook)"
    conda activate synmax-data-agent-cpu
fi

echo "🚀 Launching dashboard..."
echo "📊 Dashboard will be available at: http://127.0.0.1:8052"
echo "⏹️  Press Ctrl+C to stop the dashboard"
echo ""

# Run the dashboard
python -m src.clustering.dashboard

echo "🧘‍♀️ Dashboard stopped."
