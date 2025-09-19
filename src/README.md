## Source Code Architecture

**🧘‍♀️ Production-ready dashboard system with LLM-powered agents**

### Core Components

- **`agent/`** — LLM-powered analysis agents with natural language processing
- **`news_search/`** — Timeline storytelling dashboard with log-transformed metrics
- **`trend_analysis/`** — Multi-granularity trend analysis dashboard
- **`clustering/`** — Behavioral clustering dashboard with PCA visualization
- **`pipeline_gas_flow/`** — High-performance dashboard with precomputed caching (7,400x speedup)
- **`anomaly_detection/`** — Outlier detection and pattern identification
- **`preprocessing/`** — Canonical dataset creation pipeline (S0-S6)
- **`entity_recognition/`** — Entity resolution with fuzzy matching
- **`utils/`** — Cross-component utilities (paths, formulas, configurations)

### Standardized Dashboard Interface

**All 4 dashboards use identical `run_dashboard.py` pattern:**
```bash
python src/news_search/run_dashboard.py        # Port 8050 - Timeline storytelling
python src/trend_analysis/run_dashboard.py     # Port 8051 - Trend analysis  
python src/clustering/run_dashboard.py         # Port 8052 - Behavioral clustering
python src/pipeline_gas_flow/run_dashboard.py  # Port 8053 - Geographic flow analysis
```

### LLM Agent System

**Launch dashboards via natural language:**
```bash
python main.py --agent news --query "Launch the story dashboard"
python main.py --agent trend --query "Launch trend analysis dashboard"  
python main.py --agent clustering --query "Launch clustering dashboard"
python main.py --agent gasflow --query "Launch gas flow dashboard"
```

### Performance Optimization

**Gas flow dashboard uses precomputed caching:**
```bash
# One-time preprocessing (creates 40.9 KB cache from 302MB data)
python src/pipeline_gas_flow/precompute_data.py

# Dashboard loads instantly using cached data
python src/pipeline_gas_flow/run_dashboard.py
```

### Data Pipeline

**Preprocessing stages (S0-S6):**
```bash
# Complete canonical dataset creation
python src/preprocessing/canonical_dataset.py

# Output: data_transformed/canonical_dataset.parquet (analysis-ready)
```

### Key Features

- **Mathematical Stability**: Log transformations handle extreme pipeline values
- **Centralized Configuration**: No hardcoded ports (uses `config/dashboard_ports.json`)
- **Memory Efficiency**: DataFrame views instead of copies for large datasets
- **Agent Integration**: All components accessible via natural language queries
- **Production Ready**: Robust error handling and graceful degradation

See individual folder READMEs for detailed usage instructions.

