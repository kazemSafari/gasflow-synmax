#!/bin/bash
# Run Natural Gas Pipeline Trend Analysis
# 
# This script executes the comprehensive trend analysis pipeline including:
# - Data loading and preparation
# - Top pipeline identification and ranking
# - Multi-granularity temporal analysis  
# - Statistical trend detection and modeling
# - Comprehensive visualization generation
# - Interactive dashboard creation

set -e

# Get the repository root directory
REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT"

echo "🚀 Starting Natural Gas Pipeline Trend Analysis"
echo "Repository root: $REPO_ROOT"
echo "================================================"

# Check if conda environment is active
if [[ "$CONDA_DEFAULT_ENV" != "synmax-data-agent-cpu" ]]; then
    echo "⚠️  Warning: Expected conda environment 'synmax-data-agent-cpu' but found '$CONDA_DEFAULT_ENV'"
    echo "   Please run: conda activate synmax-data-agent-cpu"
    echo ""
fi

# Check required files exist
echo "🔍 Checking prerequisites..."

if [[ ! -f "data_transformed/canonical_dataset.parquet" ]]; then
    echo "❌ Error: Canonical dataset not found at data_transformed/canonical_dataset.parquet"
    echo "   Please ensure the preprocessing pipeline has been run first."
    exit 1
fi

if [[ ! -f "config/trend_analysis.yml" ]]; then
    echo "❌ Error: Configuration file not found at config/trend_analysis.yml"
    exit 1
fi

echo "✅ Prerequisites check passed"
echo ""

# Create results directory
mkdir -p results/trend_analysis
echo "📁 Results directory: results/trend_analysis"
echo ""

# Install additional requirements if needed
echo "📦 Checking Python dependencies..."
python -c "
import sys
required_packages = [
    'pandas', 'numpy', 'matplotlib', 'seaborn', 'plotly', 
    'statsmodels', 'scipy', 'sklearn', 'ruptures', 'yaml'
]
missing_packages = []
for package in required_packages:
    try:
        __import__(package)
    except ImportError:
        missing_packages.append(package)

if missing_packages:
    print(f'❌ Missing packages: {missing_packages}')
    print('   Please install with: pip install ' + ' '.join(missing_packages))
    sys.exit(1)
else:
    print('✅ All required packages available')
"

if [[ $? -ne 0 ]]; then
    exit 1
fi

echo ""

# Run the main analysis
echo "🔬 Executing comprehensive trend analysis..."
echo "This may take several minutes depending on data size..."
echo ""

# Set Python path and run analysis
export PYTHONPATH="$REPO_ROOT/src:$PYTHONPATH"

python src/trend_analysis/run_analysis.py

# Check if analysis completed successfully
if [[ $? -eq 0 ]]; then
    echo ""
    echo "================================================"
    echo "✅ TREND ANALYSIS COMPLETED SUCCESSFULLY!"
    echo "================================================"
    echo ""
    echo "📊 Generated outputs:"
    echo "   - System-wide trend analysis: results/trend_analysis/system_wide/"
    echo "   - Individual pipeline analysis: results/trend_analysis/individual_pipelines/"
    echo "   - Comparative analysis: results/trend_analysis/comparative/"
    echo "   - Static visualizations: results/trend_analysis/static_plots/"
    echo "   - Interactive charts: results/trend_analysis/interactive_plots/"
    echo "   - Pipeline profiles: results/trend_analysis/pipeline_profiles/"
    echo "   - Executive summary: results/trend_analysis/executive_summary.json"
    echo "   - Main dashboard: results/trend_analysis/dashboard_summary.html"
    echo ""
    echo "🌐 To view the interactive dashboard:"
    echo "   Open results/trend_analysis/dashboard_summary.html in a web browser"
    echo ""
    echo "🎮 To run the live Streamlit dashboard:"
    echo "   streamlit run src/trend_analysis/dashboard.py"
    echo ""
    echo "📋 For detailed documentation:"
    echo "   View results/trend_analysis/README.md"
    echo ""
else
    echo ""
    echo "❌ Analysis failed. Check the error messages above."
    echo "   Common issues:"
    echo "   - Missing or corrupted data file"
    echo "   - Insufficient memory for large datasets"
    echo "   - Missing Python dependencies"
    echo "   - Configuration file errors"
    exit 1
fi
