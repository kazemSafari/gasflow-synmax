# Synmax Natural Gas Pipeline Analysis Suite

**Domain-organized data analysis system for natural gas pipeline data**

## 📦 **Installation**

### 0) Download from GitHub
```bash
git clone https://github.com/kazemsafari/Synmax_Interview.git
cd Synmax_Interview
```

### 1) Install Miniconda3
If you don't already have Anaconda3 installed, install Miniconda3 as it is lightweight:
- Download from: https://docs.conda.io/en/latest/miniconda.html

### 2) Create Conda Environment
Open an Anaconda Prompt and create a new conda environment:
```bash
conda create --name synmax-data-agent-cpu python=3.11 --no-default-packages
conda activate synmax-data-agent-cpu
```

### 3) Install Requirements
Navigate to the root directory of this package and install requirements:
```bash
cd /path/to/Synmax_Interview
pip install -r requirements.txt
```

### 4) Setup API Keys
Create `api_keys.env` file in the root directory:
```bash
OPENAI_API_KEY=your_real_openai_key_here
ANTHROPIC_API_KEY=your_real_anthropic_key_here
```

### 5) Prepare Canonical Dataset (One-Time Setup)
**⚠️ Important:** Run this step **ONCE** after installation to prepare the analysis-ready dataset.

**🔄 This only needs to be done ONCE and for ALL!** After completion, the canonical dataset will be ready for all future analysis runs.

In your **conda terminal** with `synmax-data-agent-cpu` environment activated:
```bash
# Make sure you're in the repo root directory
cd /path/to/Synmax_Interview

# Run the preprocessing pipeline (takes ~10-15 minutes, ONE TIME ONLY)
python -m src.preprocessing.canonical_dataset
```

**Why This Step is Essential:**
- **Data Quality:** Transforms raw pipeline data (23.8M rows) into a clean, analysis-ready canonical dataset
- **Entity Resolution:** Uses advanced fuzzy matching to resolve 21,777 entities → 19,483 canonical entities (handles duplicate company names, location variations, etc.)
- **Missing Data Handling:** Intelligently fills gaps while preserving data integrity with audit flags
- **Performance Optimization:** Creates optimized parquet format for fast analysis queries (~2.3GB final dataset)

**What Happens During Processing:**
1. **S0.5:** Filters invalid/future records (23.8M → 22.8M rows)
2. **S1:** Text normalization + deduplication (22.8M → 22.4M rows)  
3. **S2:** Conservative missing data imputation (preserves original ER keys)
4. **S3:** Multi-stage entity resolution (exact + fuzzy + semantic matching)
5. **S4:** Applies canonical entity columns with confidence scores

**⏱️ Timing:** ~10-15 minutes (one-time setup), subsequent runs are instant (uses existing dataset)

**✅ Success Indicator:** You'll see `🎉 SUCCESS! Canonical dataset ready` when complete.


## 🚀 **Quick Start - Interactive Agents**

**🧘‍♀️ Start analyzing pipeline data in seconds with our intelligent agents:**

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

# Single query mode with LLM processing
python main.py --agent basic --query "Check data quality"
python main.py --agent anomaly --query "Find unusual patterns"
python main.py --agent news --query "Launch the story dashboard"
python main.py --agent gasflow --query "Launch gas flow dashboard"

# List all available agents
python main.py --list-agents
```

**🤖 Available Agents:**
- **Basic Data Exploration**: Schema analysis, data quality, statistics, entity counting, aggregations
- **Anomaly Detection**: Outlier detection, unusual pattern identification, pipeline monitoring  
- **Trend Analysis**: Temporal trends, seasonality, moving averages, volatility analysis
- **News Research**: Pipeline incident search, timeline storytelling with log-transformed metrics
- **Behavioral Clustering**: Pipeline grouping, operational profiling, pattern recognition
- **Gas Flow Visualization**: Fast precomputed dashboards, geographic mapping, flow patterns

**🎯 Interactive Dashboards:**
- **News Search**: http://127.0.0.1:8050 - Timeline storytelling with log-transformed visualizations
- **Trend Analysis**: http://127.0.0.1:8051 - Multi-granularity trend analysis
- **Clustering**: http://127.0.0.1:8052 - Behavioral pipeline grouping
- **Gas Flow**: http://127.0.0.1:8053 - High-performance precomputed visualizations

**💡 Example Natural Language Queries:**
- *"Launch the story dashboard"*, *"Find anomalies in pipeline operations"*
- *"Show pipeline trends over time"*, *"Search for pipeline incidents"*
- *"Cluster pipelines by behavior"*, *"Launch gas flow dashboard"*

## 🎯 **System Overview**

Complete analysis capabilities with production-ready dashboard system:
- **6 Specialized Agents**: LLM-powered analysis with natural language processing
- **4 Interactive Dashboards**: Web-based visualization with unified interface
- **Entity Resolution**: 32K+ mappings with 95%+ coverage and canonical IDs
- **Performance Optimization**: 7,400x speed gain via precomputed caching
- **Data Processing**: 23.8M records → clean canonical dataset (S0-S6 pipeline)

**📚 Additional Documentation:**
- **[ARCHITECTURE.md](ARCHITECTURE.md)**: Complete system architecture, data pipeline design, and technical implementation details
- **[ANALYSIS_QUESTIONS.md](ANALYSIS_QUESTIONS.md)**: Comprehensive guide to agent capabilities with example questions and expected outputs

## 📁 **Architecture**

```
src/                              # All source code by domain
├── agent/                        # LLM-powered analysis agents
├── news_search/                  # News timeline dashboard
├── trend_analysis/               # Multi-granularity trend dashboard  
├── clustering/                   # Behavioral clustering dashboard
├── pipeline_gas_flow/            # High-performance gas flow dashboard
├── anomaly_detection/            # Outlier detection system
├── preprocessing/                # Data pipeline (S0-S6)
├── entity_recognition/           # Entity resolution system
└── utils/                        # Cross-domain utilities

results/                          # All outputs by domain  
├── basic_data_exploration/       # Schema & quality analysis
├── trend_analysis/               # Trend results
├── anomaly_detection/            # Anomaly detection results
├── clustering/                   # Behavioral grouping
├── entity_resolution/            # Canonical mappings
└── news_search/                  # Incident tracking

KEEP/                            # Cached data for performance
├── gas_flow/                    # Precomputed dashboard data (40.9 KB)
├── clustering/                  # Pipeline behavioral profiles
└── news_search/                 # Entity-resolved news database
```

## 🔧 **Advanced Usage**

**Direct Dashboard Access** (bypass agents):
```bash
# All dashboards use the same run_dashboard.py pattern
python -m src.news_search.run_dashboard        # News timeline with log transforms
python -m src.trend_analysis.run_dashboard     # Multi-granularity trends
python -m src.clustering.run_dashboard         # Behavioral clustering  
python -m src.pipeline_gas_flow.run_dashboard  # Fast precomputed visualizations
```

**Performance Optimization** (one-time setup for gas flow):
```bash
# Precompute heavy calculations for instant dashboard loading
python -m src.pipeline_gas_flow.precompute_data  # Creates 40.9 KB cache from 302MB data
```

**Legacy Analysis Components**:
```bash
# Entity Resolution
python -m src.entity_recognition.run_entity_resolution

# Pipeline News Research  
python -m src.news_search.canonical_news_search --since 2022-01-01 --max-workers 16
# or use the helper script (loads API keys safely)
./scripts/run_canonical_news_search.sh --since 2022-01-01
```

## 📊 **Key Results & Business Value**

**Technical Achievements:**
- **23.8M Records Processed**: Complete dataset with canonical entity resolution (95%+ coverage)
- **7,400x Performance Gain**: Gas flow dashboard (302MB → 40.9 KB cached data)
- **6 Production Agents**: 100% operational with LLM integration
- **4 Interactive Dashboards**: Standardized interface with real-time insights

**Business Impact:**
- **Natural Language Interface**: LLM-powered query processing for non-technical users
- **Data Quality**: Standardized entities prevent double-counting and aliasing
- **Scalable Architecture**: Modular design enables team collaboration
- **Mathematical Rigor**: Log transformations ensure analytical stability

**Status**: Production-ready dashboard system with LLM integration ✅