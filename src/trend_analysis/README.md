# Natural Gas Pipeline Trend Analysis System

## Overview

This comprehensive trend analysis system provides deep insights into natural gas pipeline netflow patterns across multiple temporal dimensions and statistical perspectives. The system is designed to handle large-scale pipeline data with sophisticated analytical capabilities and rich visualization options.

## Features

### 🔬 Core Analysis Capabilities
- **Multi-Granularity Analysis**: Daily, weekly, monthly, quarterly, and yearly trend analysis
- **Statistical Methods**: Moving averages, seasonal decomposition, volatility analysis, growth metrics
- **Advanced Techniques**: Change point detection, trend strength assessment, Fourier analysis
- **Comparative Analysis**: Cross-pipeline performance benchmarking and correlation studies

### 🏭 Pipeline-Specific Analysis
- **Top N Pipeline Focus**: Automated identification and deep-dive analysis of top-performing pipelines
- **Operational Profiling**: Capacity utilization, efficiency metrics, stability assessment
- **Anomaly Detection**: Statistical outliers, operational issues, flow pattern irregularities
- **Seasonal Characterization**: Peak seasons, cyclical patterns, weather-driven behaviors

### 📊 Visualization Suite
- **Static Charts**: High-quality PNG visualizations for reports and presentations
- **Interactive Dashboards**: HTML-based drill-down charts with zoom and filter capabilities
- **Comparative Plots**: Multi-pipeline trend comparisons and correlation heatmaps
- **Live Dashboard**: Real-time Streamlit interface with dynamic controls

### 🌐 Dashboard Features
- **Interactive Pipeline Selection**: Dynamic filtering and multi-pipeline comparison
- **Time Range Controls**: Flexible date range and granularity selection
- **Statistical Overlays**: Trend lines, confidence bands, moving averages
- **Export Capabilities**: Data download and chart export functionality

## System Architecture

```
src/trend_analysis/
├── core_analyzer.py          # Main trend analysis engine
├── pipeline_profiler.py      # Individual pipeline deep-dive analysis
├── trend_metrics.py          # Statistical calculation utilities
├── visualizations.py         # Comprehensive plotting suite
├── dashboard.py              # Interactive Streamlit dashboard
├── run_analysis.py          # Main execution orchestrator
└── __init__.py              # Module initialization
```

## Configuration

The system is configured via `config/trend_analysis.yml`:

### Key Configuration Sections

#### Pipeline Selection
```yaml
pipeline_selection:
  ranking_metric: "total_volume"  # Ranking criteria
  top_n: 20                      # Number of top pipelines to analyze
  min_days_active: 30            # Minimum activity threshold
```

#### Time Granularity
```yaml
time_granularity:
  daily:
    enabled: true
    aggregation_method: "sum"
  weekly:
    enabled: true
    week_start: "monday"
  # ... monthly, quarterly, yearly
```

#### Analysis Methods
```yaml
trend_analysis:
  long_term_trends:
    enabled: true
    methods: ["linear_regression", "polynomial_fit", "exponential_smoothing"]
  seasonal_patterns:
    enabled: true
    methods: ["seasonal_decompose", "fourier_analysis", "seasonal_trend_loess"]
  volatility_analysis:
    enabled: true
    metrics: ["rolling_std", "garch", "coefficient_variation"]
  # ... additional methods
```

## Usage

### Quick Start

1. **Run Complete Analysis**:
   ```bash
   ./scripts/run_trend_analysis.sh
   ```

2. **View Results**:
   - Open `results/trend_analysis/dashboard_summary.html` in browser
   - Review `results/trend_analysis/README.md` for detailed documentation

3. **Launch Interactive Dashboard**:
   ```bash
   streamlit run src/trend_analysis/dashboard.py
   ```

### Python API Usage

```python
from src.trend_analysis import TrendAnalyzer, TrendVisualizer

# Initialize analyzer
analyzer = TrendAnalyzer()

# Run comprehensive analysis
results = analyzer.run_comprehensive_analysis()

# Create visualizations
visualizer = TrendVisualizer(analyzer.config, analyzer.output_dir)
viz_files = visualizer.create_system_wide_visualizations(results['system_wide'])

# Save results
analyzer.save_results(results)
```

### Individual Components

#### Core Analysis Only
```python
from src.trend_analysis.core_analyzer import TrendAnalyzer

analyzer = TrendAnalyzer()
analyzer.load_and_prepare_data()
top_pipelines = analyzer.identify_top_pipelines()
aggregations = analyzer.create_temporal_aggregations()
system_results = analyzer.analyze_system_wide_trends(aggregations)
```

#### Pipeline Profiling
```python
from src.trend_analysis.pipeline_profiler import PipelineProfiler

profiler = PipelineProfiler(config)
profile = profiler.create_pipeline_profile(pipeline_name, pipeline_data)
```

#### Custom Visualizations
```python
from src.trend_analysis.visualizations import TrendVisualizer

visualizer = TrendVisualizer(config, output_dir)
static_files = visualizer.create_comparative_visualizations(results)
```

## Data Requirements

### Input Data Format
- **File**: `data_transformed/canonical_dataset.parquet`
- **Required Columns**:
  - `eff_gas_day`: Date column (datetime)
  - `scheduled_quantity`: Flow volume (numeric)
  - `rec_del_sign`: Receipt/delivery indicator (1/-1)
  - `pipeline_name` or `er_pipeline_name_canonical`: Pipeline identifier
  - `loc_name`: Location name
  - `connecting_pipeline`: Connected pipeline information

### Data Processing
The system automatically:
- Calculates netflow as `scheduled_quantity * rec_del_sign`
- Handles missing values and data gaps
- Applies entity resolution for consistent pipeline naming
- Filters by date ranges and minimum activity thresholds

## Output Structure

```
results/trend_analysis/
├── dashboard_summary.html              # Main interactive dashboard
├── executive_summary.json             # Key insights and recommendations
├── README.md                          # Results documentation
├── pipeline_rankings.csv              # Pipeline performance rankings
├── 
├── system_wide/                       # System-wide analysis
│   ├── daily/
│   │   ├── system_wide_daily_data.csv
│   │   ├── system_wide_daily_moving_averages.csv
│   │   ├── system_wide_daily_volatility.csv
│   │   └── system_wide_daily_growth.csv
│   ├── weekly/ ... monthly/ ... quarterly/ ... yearly/
├── 
├── individual_pipelines/              # Pipeline-specific analysis
│   └── [Pipeline Name]/
│       ├── daily_data.csv
│       ├── weekly_data.csv
│       ├── monthly_data.csv
│       └── [granularity]_data.xlsx
├── 
├── comparative/                       # Cross-pipeline analysis
│   └── pipeline_comparison_summary.csv
├── 
├── pipeline_profiles/                 # Detailed pipeline profiles
│   └── [Pipeline Name]_profile.json
├── 
├── static_plots/                      # Static visualizations
│   ├── system_wide/
│   ├── individual_pipelines/
│   └── comparative/
├── 
└── interactive_plots/                 # Interactive charts
    ├── system_wide/
    ├── individual_pipelines/
    └── comparative/
```

## Statistical Methods

### Moving Averages
- **Simple Moving Average (SMA)**: Equal-weighted average over rolling windows
- **Exponential Moving Average (EMA)**: Exponentially-decaying weighted average
- **Weighted Moving Average (WMA)**: Linear-weighted moving average

### Seasonal Decomposition
- **Classical Decomposition**: Additive/multiplicative trend-seasonal-residual breakdown
- **STL Decomposition**: Seasonal and Trend decomposition using Loess
- **Seasonal Strength**: Quantitative measure of seasonal vs. residual variance

### Volatility Analysis
- **Rolling Standard Deviation**: Time-varying volatility measurement
- **Coefficient of Variation**: Normalized volatility relative to mean
- **GARCH Modeling**: Advanced volatility modeling for financial time series

### Change Point Detection
- **PELT Algorithm**: Pruned Exact Linear Time change point detection
- **Dynamic Programming**: Optimal segmentation with penalty-based selection
- **Ruptures Library**: Multiple change point detection algorithms

### Trend Strength
- **Linear Regression**: Simple trend slope and R-squared assessment
- **Mann-Kendall Test**: Non-parametric trend significance testing
- **Stationarity Tests**: Augmented Dickey-Fuller and KPSS tests

## Performance Considerations

### Memory Management
- **Chunked Processing**: Large datasets processed in configurable chunks
- **Selective Loading**: Only required columns loaded into memory
- **Efficient Aggregation**: Pandas groupby operations optimized for speed

### Parallel Processing
- **Multi-threading**: Pipeline analysis parallelized across top pipelines
- **Vectorized Operations**: NumPy/Pandas vectorization for mathematical operations
- **Caching**: Intermediate results cached to avoid recomputation

### Scalability
- **Top N Focus**: Analysis concentrated on most relevant pipelines
- **Configurable Depth**: Analysis depth adjustable via configuration
- **Progressive Refinement**: Coarse-to-fine analysis progression

## Dependencies

### Core Requirements
```
pandas >= 1.5.0
numpy >= 1.21.0
matplotlib >= 3.5.0
seaborn >= 0.11.0
plotly >= 5.0.0
statsmodels >= 0.13.0
scipy >= 1.7.0
scikit-learn >= 1.0.0
```

### Additional Libraries
```
ruptures >= 1.1.0     # Change point detection
pyyaml >= 6.0         # Configuration management
streamlit >= 1.20.0   # Interactive dashboard
openpyxl >= 3.0.0     # Excel export support
```

## Troubleshooting

### Common Issues

#### Memory Errors
- **Reduce `chunk_size`** in configuration
- **Decrease `top_n`** pipeline count  
- **Limit time range** for analysis
- **Disable memory-intensive methods** (seasonal decomposition)

#### Performance Issues
- **Enable parallel processing** in configuration
- **Reduce visualization complexity** (fewer plots, smaller figures)
- **Use sampling** for very large datasets
- **Optimize moving average windows** (fewer/smaller windows)

#### Data Issues
- **Check data completeness** - ensure canonical dataset exists
- **Verify column names** - match expected schema
- **Validate date ranges** - ensure sufficient data coverage
- **Review entity resolution** - canonical names properly applied

#### Configuration Errors
- **YAML syntax** - validate configuration file format
- **Parameter ranges** - ensure valid parameter values
- **Method availability** - check all required libraries installed
- **Path issues** - verify relative/absolute path configurations

### Debug Mode
Enable detailed logging by setting environment variable:
```bash
export TREND_ANALYSIS_DEBUG=true
python src/trend_analysis/run_analysis.py
```

## Extension Points

### Custom Metrics
Add new statistical methods in `trend_metrics.py`:
```python
def custom_trend_metric(self, series: pd.Series) -> Dict:
    # Implement custom analysis
    return results
```

### New Visualizations
Extend `visualizations.py` with additional chart types:
```python
def create_custom_chart(self, data: pd.DataFrame) -> go.Figure:
    # Implement custom visualization
    return fig
```

### Additional Granularities
Add new time aggregations in `core_analyzer.py`:
```python
# Add to create_temporal_aggregations method
if time_config['custom_granularity']['enabled']:
    # Implement custom aggregation logic
```

## License & Support

This trend analysis system is part of the Synmax Interview Project and is designed for natural gas pipeline data analysis applications.

For technical support or feature requests, review the source code documentation and configuration options, or extend the system using the provided extension points.
