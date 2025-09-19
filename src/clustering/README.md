# Pipeline Clustering Analysis Dashboard

Interactive Dash dashboard for exploring pipeline clustering analysis results. Displays static clustering visualizations and interactive netflow curves by cluster.

## Features

### Static Visualizations
- **Model Selection Plot**: Elbow and silhouette analysis for optimal K selection
- **Principal Component Analysis**: 2D PCA scatter plot with feature loading arrows
- **Behavioral Profiles**: Radar chart showing cluster characteristics
- **Feature Distributions**: Violin plots showing cluster-wise feature distributions

### Interactive Components
- **Cluster Selection**: Dropdown menu to select different clusters
- **Dynamic Netflow Curves**: Top 5 pipelines by netflow for selected cluster
- **Cluster Summary**: Real-time statistics for the selected cluster
- **Summary Table**: Complete cluster statistics overview

## Usage

### Running the Dashboard

#### Option 1: Shell Script (Recommended)
```bash
./scripts/run_clustering_dashboard.sh
```

#### Option 2: Python Module
```bash
python src/clustering/run_dashboard.py
```

#### Option 3: Direct Python
```bash
cd src/clustering
python run_dashboard.py
```

### Accessing the Dashboard
- Dashboard will be available at: Port specified in `config/dashboard_ports.json`
- Use Ctrl+C to stop the dashboard

## Prerequisites

### Required Data Files
The dashboard requires the following files to be present:

**Clustering Results** (in `results/clustering/`):
- `pipeline_profiles_labeled.csv` - Pipeline profiles with cluster assignments
- `elbow_silhouette.png` - Model selection visualization
- `pca_plot_improved.png` - PCA analysis plot
- `company_labeled_radar_chart.png` - Cluster behavioral profiles
- `cluster_1_violin.png` - Feature distribution for cluster 1
- `cluster_2_violin.png` - Feature distribution for cluster 2  
- `cluster_3_violin.png` - Feature distribution for cluster 3

**Source Data**:
- `data_transformed/canonical_dataset.parquet` - Canonical pipeline dataset

### Generate Required Files
If clustering results are missing, run:

```bash
# Generate clustering analysis
python src/clustering/canonical_clustering.py

# Generate violin plots (SHAP analysis)
python src/clustering/shap_explainer.py
```

### Dependencies
- `dash` - Web dashboard framework
- `plotly` - Interactive plotting
- `pandas` - Data manipulation
- `numpy` - Numerical computations

## Dashboard Components

### ClusteringDashboard Class
Main dashboard controller that handles:
- Data loading with caching
- Cluster name extraction from analysis
- Netflow curve generation
- Image encoding for display

Key Methods:
- `load_clustering_results()` - Load pipeline profiles with cluster labels
- `load_daily_data()` - Compute daily netflow aggregates
- `get_cluster_names()` - Extract cluster names from top pipelines
- `get_top_netflow_pipelines()` - Get top N pipelines per cluster
- `create_netflow_curves_plot()` - Generate interactive time series

### Layout Structure
1. **Header Section** - Title and description
2. **Static Analysis** - Grid of clustering visualization images
3. **Interactive Section** - Dropdown controls and dynamic plots
4. **Summary Tables** - Cluster statistics and information

### Color Coordination
Dashboard uses the same color scheme as the static clustering analysis:
- Cluster 0: Black
- Cluster 1: Red  
- Cluster 2: Blue
- Cluster 3: Green
- Cluster 4: Orange
- Cluster 5: Purple

## Technical Details

### Data Processing
- **Netflow Calculation**: Uses log-transformed `log_signed_quantity` from daily pipeline aggregates
- **Top Pipeline Selection**: Ranked by absolute total netflow within each cluster
- **Cluster Naming**: Based on the highest netflow pipeline in each cluster

### Performance Optimizations
- **Lazy Loading**: Data loaded only when first accessed
- **Caching**: Results cached in memory to avoid repeated computations
- **Base64 Encoding**: Images encoded for efficient web display

### Responsive Design
- Desktop-optimized layout with single scrollable page
- Grid-based responsive layout using Dash CSS framework
- Consistent styling with project color scheme

## Troubleshooting

### Common Issues

**Missing Files Error**:
```
❌ Error: Missing required clustering result files
```
**Solution**: Run the clustering analysis first:
```bash
python src/clustering/canonical_clustering.py
python src/clustering/shap_explainer.py
```

**Port Already in Use**:
```
Address already in use
```
**Solution**: Kill the existing process or use a different port:
```bash
python src/clustering/run_dashboard.py --port 8051
```

**Import Errors**:
```
ModuleNotFoundError: No module named 'dash'
```
**Solution**: Install required dependencies:
```bash
pip install dash plotly pandas numpy
```

### Environment Setup

Ensure you're in the correct conda environment:
```bash
conda activate synmax-data-agent-cpu
```

### Verification

To verify the dashboard is working:
1. Check that all required files exist in `results/clustering/`
2. Confirm canonical dataset exists in `data_transformed/`
3. Test data loading by importing the dashboard class:
   ```python
   from src.clustering.dashboard import ClusteringDashboard
   dashboard = ClusteringDashboard()
   profiles = dashboard.load_clustering_results()
   print(f"Loaded {len(profiles)} pipeline profiles")
   ```

## API Integration

The dashboard is designed for both standalone use and programmatic integration:

```python
from src.clustering.dashboard import ClusteringDashboard

# Create dashboard instance
dashboard = ClusteringDashboard()

# Access clustering data
profiles = dashboard.load_clustering_results()
cluster_names = dashboard.get_cluster_names()
top_pipelines = dashboard.get_top_netflow_pipelines(cluster_id=0, top_n=5)

# Generate plots programmatically
fig = dashboard.create_netflow_curves_plot(cluster_id=0)
```
