#!/usr/bin/env bash
# 🧘‍♀️ Run Individual EDA Analysis
# Run specific analysis modules from the EDA dashboard

set -euo pipefail

# Project root detection
PROJECT_ROOT="$(git rev-parse --show-toplevel 2>/dev/null || echo "${PWD}")"
cd "${PROJECT_ROOT}"

# Configuration
CONDA_ENV="synmax-data-agent-cpu"
LOG_FILE="individual_eda.log"

# Available analysis modules
AVAILABLE_ANALYSES=(
    "market_share"
    "geographic" 
    "transaction_flow"
    "network_topology"
    "volume_patterns"
    "temporal_patterns"
    "correlations"
    "market_structure"
)

# Function to show usage
show_usage() {
    echo "🧘‍♀️ Individual EDA Analysis Runner"
    echo "=================================="
    echo ""
    echo "Usage: $0 <analysis_name>"
    echo ""
    echo "Available analyses:"
    for analysis in "${AVAILABLE_ANALYSES[@]}"; do
        echo "  • ${analysis}"
    done
    echo ""
    echo "Examples:"
    echo "  $0 market_share          # Run market share analysis only"
    echo "  $0 geographic            # Run geographic distribution only"
    echo "  $0 temporal_patterns     # Run temporal patterns only"
    echo ""
}

# Function to log with timestamp
log_with_timestamp() {
    echo "[$(date '+%Y-%m-%d %H:%M:%S')] $1" | tee -a "${LOG_FILE}"
}

# Function to validate analysis name
validate_analysis() {
    local analysis_name="$1"
    
    for valid_analysis in "${AVAILABLE_ANALYSES[@]}"; do
        if [[ "${analysis_name}" == "${valid_analysis}" ]]; then
            return 0
        fi
    done
    
    echo "❌ Invalid analysis name: ${analysis_name}"
    echo ""
    show_usage
    exit 1
}

# Function to run specific analysis
run_individual_analysis() {
    local analysis_name="$1"
    local python_module="src.eda_dashboard.${analysis_name}"
    
    log_with_timestamp "🚀 Starting ${analysis_name} analysis..."
    
    # Initialize conda for bash
    eval "$(conda shell.bash hook)"
    conda activate "${CONDA_ENV}"
    
    # Load API keys if available
    if [[ -f "api_keys.env" ]]; then
        source api_keys.env
    fi
    
    # Create results directory
    mkdir -p "results/eda_dashboard/${analysis_name}"
    
    # Run the specific analysis
    if python -m "${python_module}" 2>&1 | tee -a "${LOG_FILE}"; then
        log_with_timestamp "✅ ${analysis_name} analysis completed successfully!"
        
        # Show results location
        local results_dir="results/eda_dashboard/${analysis_name}"
        if [[ -d "${results_dir}" ]]; then
            local file_count=$(find "${results_dir}" -type f | wc -l)
            echo ""
            echo "📁 Results saved to: ${results_dir}"
            echo "📊 Files generated: ${file_count}"
            echo ""
            echo "Generated files:"
            find "${results_dir}" -type f -name "*.png" -o -name "*.csv" -o -name "*.json" | sort | while read -r file; do
                echo "  • $(basename "${file}")"
            done
        fi
        
        return 0
    else
        log_with_timestamp "❌ ${analysis_name} analysis failed!"
        return 1
    fi
}

# Main execution
main() {
    # Check if analysis name provided
    if [[ $# -eq 0 ]]; then
        show_usage
        exit 1
    fi
    
    local analysis_name="$1"
    
    # Validate analysis name
    validate_analysis "${analysis_name}"
    
    # Check conda environment exists
    if ! conda env list | grep -q "^${CONDA_ENV} "; then
        echo "❌ Conda environment '${CONDA_ENV}' not found!"
        exit 1
    fi
    
    # Check data file exists
    if [[ ! -f "data_transformed/canonical_dataset.parquet" ]]; then
        echo "❌ Required data file not found: data_transformed/canonical_dataset.parquet"
        exit 1
    fi
    
    echo "🧘‍♀️ Individual EDA Analysis: ${analysis_name}"
    echo "=============================================="
    echo "📁 Project root: ${PROJECT_ROOT}"
    echo "🐍 Conda environment: ${CONDA_ENV}"
    echo "📄 Log file: ${LOG_FILE}"
    echo ""
    
    # Run the analysis
    if run_individual_analysis "${analysis_name}"; then
        echo ""
        echo "🎉 Analysis completed successfully!"
        exit 0
    else
        echo ""
        echo "💥 Analysis failed!"
        exit 1
    fi
}

# Handle script interruption
trap 'log_with_timestamp "⚠️ Script interrupted by user"; exit 130' INT TERM

# Execute main function
main "$@"
