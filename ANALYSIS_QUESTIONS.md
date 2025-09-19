## Analysis Questions and Examples

This document lists example questions that each analysis agent can answer and notes the expected outputs. Each agent specializes in different aspects of the pipeline data analysis.

### 🔍 Anomaly Detection Agent (`anomaly_agent.py`)

**What it does:** Detects unusual patterns, spikes, and anomalies in pipeline data using rolling z-score analysis.

**Example Questions:**
- "Find anomalies in the pipeline data"
- "Detect unusual patterns in gas flow"
- "Are there any outliers in the netflow data?"
- "Show me abnormal spikes in pipeline volumes"
- "Identify irregular patterns across pipelines" 
- "Find yearly anomalies across time periods"
- "Detect annual anomaly trends"

**Expected Outputs:** 
- CSV files with anomaly flags and z-scores in `results/anomaly_detection/`
- PNG visualizations showing anomalies for each pipeline
- Summary statistics of anomaly counts per pipeline
- Yearly comparison plots for temporal anomaly analysis

---

### 📰 News & Incident Search Agent (`news_agent.py`)

**What it does:** Provides news search analysis, causal inference between news events and operational data, and interactive timeline storytelling.

**Example Questions:**
- "Launch the story dashboard"
- "Show me the timeline visualization" 
- "Start the news dashboard"
- "Open the incident story dashboard"
- "Analyze news events and operational impact"
- "Create a timeline story of pipeline incidents"

**Expected Outputs:**
- Interactive Dash dashboard at `http://localhost:8050`
- Timeline storytelling with news events annotated on operational charts
- Entity-specific deep-dive analysis with dropdown selection
- News-to-operations correlation analysis
- Daily aggregation matching news dates to operational days

---

### 📈 Trend Analysis Agent (`trend_agent.py`) 

**What it does:** Comprehensive trend analysis of pipeline netflow data across multiple time granularities with interactive visualization.

**Example Questions:**
- "Launch the trend dashboard"
- "Show me pipeline trends"  
- "Start the trend analysis"
- "Open trend visualization"
- "Analyze netflow patterns over time"
- "Show moving averages for pipeline flows"
- "Display seasonal decomposition of gas volumes"
- "Analyze volatility in pipeline data"

**Expected Outputs:**
- Interactive Dash dashboard at `http://localhost:8051`
- Trend analysis across daily, weekly, monthly, quarterly, yearly granularities
- Moving averages, seasonal decomposition, growth rate analysis
- Volatility analysis and change point detection
- Top 20 pipeline analysis with company abbreviations
- Professional visualizations with readable fonts and dark theme

---

### 🔍 Clustering Analysis Agent (`clustering_agent.py`)

**What it does:** Pipeline behavioral clustering analysis using K-means, PCA visualization, and feature distribution analysis.

**Example Questions:**
- "Launch the clustering dashboard"
- "Show me behavioral analysis of pipelines"
- "Start the clustering analysis" 
- "Open cluster visualization"
- "Analyze pipeline behavioral groups"
- "Show me pipeline clusters with PCA"
- "Display behavioral profiling of pipeline companies"
- "Analyze feature distributions across clusters"
- "Show K-means grouping results"

**Expected Outputs:**
- Interactive Dash dashboard at `http://localhost:8052`
- Model selection plots (elbow method, silhouette analysis)
- PCA scatter plot with feature loading arrows and cluster separation
- Behavioral radar chart showing cluster characteristics
- Violin plots with feature distributions and SHAP explainability
- Interactive netflow curves for top pipelines within each cluster
- Real-time cluster summary statistics with color coordination

---

### 🌊 Gas Flow Dashboard Agent (`gas_flow_dashboard_agent.py`)

**What it does:** Comprehensive gas flow visualization and analysis focusing on receipt vs delivery patterns, geographic distribution, and state-level flow analysis with interactive dashboard visualization.

**Example Questions:**
- "Show me the gas flow dashboard"
- "Launch pipeline gas flow visualization"
- "Gas flow dash app"
- "Start the gas flow analysis dashboard"
- "Display pipeline flow patterns"
- "Show me gas delivery and receipt analysis"
- "Open gas flow interactive dashboard"
- "Visualize pipeline netflow patterns"
- "Launch flow mapping dashboard"
- "Show gas flow geographic distribution"

**Expected Outputs:**
- Interactive Dash dashboard at `http://127.0.0.1:8053`
- Net flow by category analysis (all categories, receipt vs delivery)
- State flow balance distribution (producer/consumer classification)
- Interactive pattern analysis with dropdown selection:
  - Gas flow patterns (production vs consumption scatter plot)
  - Infrastructure distribution (locations vs pipelines analysis)
- Top 15 states by net flow with color-coded flow types
- Interactive gas flow map with triangular/square markers by flow type
- LLM-generated data insights including:
  - Top gas producing states with net flow statistics
  - Top gas consuming states with import volumes
  - Flow patterns by category (export/import/balanced)
  - Dataset overview (total records, states, pipelines)

**Unique Focus Areas (not covered by other agents):**
- Geographic flow distribution and state-level analysis
- Receipt vs delivery transaction analysis
- Infrastructure distribution visualization
- Interactive flow pattern mapping
- Net flow classification and geographic visualization
- State-by-state producer/consumer analysis

---

## LLM vs Stub Processing

### LLM Processing (Recommended)
- **Activate:** Set environment variable `USE_LLM=true` or pass `use_llm=True` to agent
- **Capabilities:** Natural language understanding, context-aware tool selection, flexible query interpretation
- **Requirements:** Valid `OPENAI_API_KEY` in `api_keys.env`

### Stub Processing (Keyword-based)
- **Activate:** Default behavior or set `USE_LLM=false`
- **Capabilities:** Fast keyword matching for well-defined queries
- **Requirements:** No API keys needed

## Testing Different Agents

Each agent can be tested independently:

```bash
# Test anomaly detection
python -m src.agent.anomaly_agent

# Test news analysis  
python -m src.agent.news_agent

# Test trend analysis
python -m src.agent.trend_agent

# Test clustering analysis
python -m src.agent.clustering_agent

# Test gas flow dashboard
python -m src.agent.gas_flow_dashboard_agent
```

## Port Management

All dashboards use different ports to allow simultaneous operation:
- **News Dashboard:** `http://localhost:8050`
- **Trend Dashboard:** `http://localhost:8051` 
- **Clustering Dashboard:** `http://localhost:8052`
- **Gas Flow Dashboard:** `http://127.0.0.1:8053`

Port configuration is managed through `config/dashboard_ports.json` and `src/utils/dashboard_ports.py`.

## Data Requirements

### Preprocessing (canonical dataset)
- **Required:** `data_transformed/canonical_dataset.parquet`
- **Questions:** 
  - "What fraction of raw unique names consolidate into canonical entities per key column?"
  - "How many canonical entities exist for pipeline_name, connecting_pipeline, connecting_entity, loc_name?"

### Expected Outputs by Analysis Type

**EDA (temporal):**
- Daily stats CSV/XLSX in `results/eda/`
- Plots: `daily_record_counts.png`, `monthly_seasonal_patterns.png`

**Anomaly Detection:**
- Annotated plots and CSV files in `results/anomaly_detection/`
- Pipeline-specific anomaly visualizations

**News/Incident Search:**
- JSON payloads in `results/news_search/`
- Interactive dashboard with timeline storytelling

**Trend Analysis:**
- Comprehensive analysis results in `results/trend_analysis/`
- Multi-granularity trend visualizations

**Clustering Analysis:**
- Behavioral analysis results in `results/clustering/`
- PCA plots, radar charts, violin plots with SHAP analysis

**Gas Flow Analysis:**
- Static PNG charts in `results/pipeline_gas_flow/charts/`
- Interactive HTML maps in `results/pipeline_gas_flow/interactive_maps/`
- CSV data files with flow analysis and geographic distribution
- Interactive dashboard with multiple visualization sections

---

### 🔍 Basic Data Exploration Agent (`basic_exploration_agent.py`)

**What it does:** Provides fundamental data profiling, schema analysis, and statistical exploration without complex visualizations or analytics.

**Example Questions:**

**Schema & Structure:**
- "What columns are in the dataset?"
- "What are the data types of each column?"
- "How many rows and columns does the dataset have?"  
- "Show me sample values for each column"
- "What are the canonical vs original column names?"
- "Which columns have entity resolution applied?"
- "What's the file size and memory usage?"
- "Show me the dataset schema"

**Data Quality & Validation:**
- "Which columns have missing data?"
- "What percentage of each column is complete?"
- "Are there any duplicate records?"
- "Which columns have the highest data quality?"
- "Show me data completeness summary"
- "What columns have the most missing values?"
- "Check data integrity across key columns"
- "What's the overall data quality score?"
- "Analyze missing data patterns"

**Basic Statistical Summaries:**
- "What are the basic statistics for scheduled_quantity?"
- "Show me value ranges for numeric columns"  
- "What are min/max/mean values for key metrics?"
- "Show me quartiles and percentiles"
- "What's the standard deviation of gas volumes?"
- "Compute basic statistics for all numeric columns"
- "What's the distribution of data over time?"

**Entity Counting & Exploration:**
- "How many unique pipelines are there?"
- "Count unique locations in the dataset"
- "How many different companies/entities?"
- "What are the most common pipeline names?"
- "Show me the top states by number of transactions"
- "List all unique categories in the data"
- "What's the pipeline name consolidation ratio?"
- "How many canonical entities were created from raw names?"
- "Show me top values for any column"
- "Analyze entity consolidation between original and canonical columns"

**Basic Aggregations:**
- "Total scheduled quantity across all records"
- "Average daily transaction volume"
- "Count transactions by state"
- "Sum volumes by pipeline category"  
- "Group transaction counts by month/year"
- "Aggregate data by state"
- "Aggregate data by category"
- "Summarize data by multiple dimensions"

**Expected Outputs:**
- Console-printed summaries with key insights
- CSV files in `results/basic_data_exploration/`:
  - `schema_analysis.csv` - Column metadata and categorization
  - `data_quality_report.csv` - Quality scores and missing data analysis
  - `basic_statistics.csv` - Statistical summaries for numeric columns
  - `entity_analysis.csv` - Entity counts and consolidation metrics
  - `aggregation_by_*.csv` - Dimensional aggregation results
- Tabular data suitable for further analysis
- No visualizations (focused on data profiling)

---

### 📊 Agent Hub Integration (`main.py`)

**What it does:** Central entry point for all data analysis agents with unified CLI and interactive selection.

**Usage Examples:**
```bash
# Interactive agent selection
python main.py

# Direct agent access  
python main.py --agent basic      # Basic data exploration
python main.py --agent anomaly    # Anomaly detection
python main.py --agent trend      # Trend analysis
python main.py --agent news       # News research
python main.py --agent clustering # Behavioral clustering  
python main.py --agent gasflow    # Gas flow visualization

# Single query mode
python main.py --agent basic --query "Check data quality"
python main.py --agent anomaly --query "Find unusual patterns"

# List all available agents
python main.py --list-agents
```

**Features:**
- **6 Specialized Agents**: Each with unique capabilities and data analysis focus
- **LLM & Keyword Processing**: Choose between AI-powered or fast keyword-based query processing
- **Interactive Mode**: Browse agents and ask questions in natural language
- **Single Query Mode**: Execute specific queries directly via CLI
- **Graceful Error Handling**: Robust handling of user input and agent failures
- **Comprehensive Help**: Built-in examples and usage guidance for each agent

---

This document serves as a comprehensive guide for testing and using each specialized agent within the pipeline data analysis system.