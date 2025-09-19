#!/usr/bin/env bash
# 🧘‍♀️ Run EDA Dashboard Analysis
# Comprehensive exploratory data analysis for natural gas pipeline operations

set -euo pipefail

# Project root detection
PROJECT_ROOT="$(git rev-parse --show-toplevel 2>/dev/null || echo "${PWD}")"
cd "${PROJECT_ROOT}"

# Configuration
CONDA_ENV="synmax-data-agent-cpu"
LOG_FILE="dashboard_eda.log"
PYTHON_MODULE="src.eda_dashboard.dashboard"

echo "🧘‍♀️ EDA Dashboard Analysis"
echo "=========================="
echo "📁 Project root: ${PROJECT_ROOT}"
echo "🐍 Conda environment: ${CONDA_ENV}"
echo "📄 Log file: ${LOG_FILE}"
echo ""

# Function to log with timestamp
log_with_timestamp() {
    echo "[$(date '+%Y-%m-%d %H:%M:%S')] $1" | tee -a "${LOG_FILE}"
}

# Function to check conda environment
check_conda_env() {
    if ! conda env list | grep -q "^${CONDA_ENV} "; then
        echo "❌ Conda environment '${CONDA_ENV}' not found!"
        echo "   Please create it first or update the CONDA_ENV variable."
        exit 1
    fi
}

# Function to activate conda environment
activate_conda() {
    log_with_timestamp "🔄 Activating conda environment: ${CONDA_ENV}"
    
    # Initialize conda for bash
    eval "$(conda shell.bash hook)"
    
    # Activate environment
    conda activate "${CONDA_ENV}"
    
    # Verify activation
    if [[ "${CONDA_DEFAULT_ENV:-}" != "${CONDA_ENV}" ]]; then
        echo "❌ Failed to activate conda environment: ${CONDA_ENV}"
        exit 1
    fi
    
    log_with_timestamp "✅ Conda environment activated: $(python --version)"
}

# Function to load API keys
load_api_keys() {
    if [[ -f "api_keys.env" ]]; then
        log_with_timestamp "🔑 Loading API keys from api_keys.env"
        source api_keys.env
    else
        log_with_timestamp "⚠️  No api_keys.env file found (optional)"
    fi
}

# Function to verify data availability
verify_data() {
    local data_file="data_transformed/canonical_dataset.parquet"
    
    if [[ ! -f "${data_file}" ]]; then
        echo "❌ Required data file not found: ${data_file}"
        echo "   Please ensure the canonical dataset is available."
        exit 1
    fi
    
    local file_size=$(du -h "${data_file}" | cut -f1)
    log_with_timestamp "✅ Data file found: ${data_file} (${file_size})"
}

# Function to run the analysis
run_analysis() {
    log_with_timestamp "🚀 Starting EDA Dashboard Analysis..."
    
    # Create results directory
    mkdir -p results/eda_dashboard
    
    # Run the Python module
    if python -m "${PYTHON_MODULE}" 2>&1 | tee -a "${LOG_FILE}"; then
        log_with_timestamp "✅ EDA Dashboard Analysis completed successfully!"
        return 0
    else
        log_with_timestamp "❌ EDA Dashboard Analysis failed!"
        return 1
    fi
}

# Function to show results summary
show_results() {
    log_with_timestamp "📊 Analysis Results Summary"
    
    local results_dir="results/eda_dashboard"
    
    if [[ -d "${results_dir}" ]]; then
        echo ""
        echo "📁 Results saved to: ${results_dir}"
        echo "📋 Dashboard report: ${results_dir}/dashboard_report.json"
        echo "📈 Executive summary: ${results_dir}/executive_summary.json"
        echo ""
        echo "📂 Analysis folders created:"
        
        for folder in "${results_dir}"/*; do
            if [[ -d "${folder}" ]]; then
                local folder_name=$(basename "${folder}")
                local file_count=$(find "${folder}" -type f | wc -l)
                echo "  • ${folder_name}/ (${file_count} files)"
            fi
        done
        
        # Show dashboard report summary if available
        if [[ -f "${results_dir}/dashboard_report.json" ]]; then
            echo ""
            echo "📊 Execution Summary:"
            python -c "
import json, sys
try:
    with open('${results_dir}/dashboard_report.json', 'r') as f:
        report = json.load(f)
    
    exec_info = report.get('analysis_execution', {})
    success_count = len(exec_info.get('successful_analyses', []))
    total_count = success_count + len(exec_info.get('failed_analyses', []))
    success_rate = exec_info.get('success_rate', 0) * 100
    
    print(f'  • Total analyses: {total_count}')
    print(f'  • Successful: {success_count}') 
    print(f'  • Success rate: {success_rate:.1f}%')
    
    if 'dashboard_info' in report:
        runtime = report['dashboard_info'].get('total_runtime_seconds', 0)
        print(f'  • Total runtime: {runtime:.1f}s')
        
except Exception as e:
    print(f'  Error reading dashboard report: {e}')
" 2>/dev/null || echo "  (Dashboard report details not available)"
        fi
    else
        echo "⚠️  Results directory not found: ${results_dir}"
    fi
}

# Main execution
main() {
    log_with_timestamp "🧘‍♀️ Starting EDA Dashboard Analysis Pipeline"
    
    # Pre-flight checks
    check_conda_env
    verify_data
    
    # Setup
    activate_conda
    load_api_keys
    
    # Run analysis
    if run_analysis; then
        show_results
        log_with_timestamp "🎉 EDA Dashboard Analysis pipeline completed successfully!"
        exit 0
    else
        log_with_timestamp "💥 EDA Dashboard Analysis pipeline failed!"
        exit 1
    fi
}

# Handle script interruption
trap 'log_with_timestamp "⚠️ Script interrupted by user"; exit 130' INT TERM

# Execute main function
main "$@"
