# Agent Module

Clean, modular implementation of a data analysis agent with configurable query processing.
Supports both stub (keyword-based) and LLM-powered natural language understanding.

## Architecture

```
src/agent/
├── __init__.py                 # Module initialization
├── base_agent.py               # Base agent class with dependency injection
├── query_processor.py          # Abstract query processors (Stub & LLM)
├── anomaly_agent.py            # Specialized anomaly detection agent  
├── news_agent.py               # Specialized news feed/search agent with causal inference
├── trend_agent.py              # Trend analysis and dashboard agent
├── clustering_agent.py         # Clustering analysis and behavioral profiling
├── gas_flow_dashboard_agent.py # Gas flow visualization and geographic analysis
├── basic_exploration_agent.py  # Basic data profiling and schema analysis
├── cli.py                     # Command-line interface for demonstrations
└── README.md                  # This file
```

## Design Principles

- **Modular**: Each task is its own method, following python_rules
- **Independent**: No imports from data_agent_dep (self-contained)  
- **Configurable**: Easy switching between stub and LLM processing
- **Tool-based**: Agents register and execute specialized tools
- **Robust**: Graceful fallback from LLM to stub on failures
- **Clean**: Proper main guards, class structure, and type hints

## Usage

### Standalone Execution

```bash
# Run anomaly agent in stub mode (default)
python -m src.agent.anomaly_agent

# Run anomaly agent in LLM mode
USE_LLM=true python -m src.agent.anomaly_agent

# Run news agent in stub mode (default)
python -m src.agent.news_agent

# Run news agent in LLM mode
USE_LLM=true python -m src.agent.news_agent

# Test basic exploration agent in stub mode (default)
python -m src.agent.basic_exploration_agent

# Test basic exploration agent in LLM mode
USE_LLM=true python -m src.agent.basic_exploration_agent

# Run CLI in demo mode (tests both modes)
python -m src.agent.cli demo

# Run CLI in interactive mode  
python -m src.agent.cli
```

### Programmatic Usage

```python
from src.agent.anomaly_agent import AnomalyAgent
from src.agent.basic_exploration_agent import BasicDataExplorationAgent

# Initialize anomaly agent
agent = AnomalyAgent(use_llm=False)
agent.initialize()

# Initialize basic exploration agent
basic_agent = BasicDataExplorationAgent(use_llm=True)
basic_agent.initialize()

# Query the agents (same interface for both modes)
result = agent.query("Find anomalies in pipeline data")
basic_result = basic_agent.query("What columns are in the dataset?")

print(result['response'])
print(basic_result['response'])
```

### Query Processor Testing

```bash
# Test both query processors independently
python -m src.agent.query_processor
```

## Features

### BaseAgent Class (Dependency Injection)
- Built-in data loading (Polars + DuckDB)
- Configurable query processing via dependency injection
- Tool registration and execution framework
- Dataset card generation and error handling

### QueryProcessor Classes
- **StubQueryProcessor**: Fast keyword-based intent detection
- **LLMQueryProcessor**: OpenAI API integration with intelligent planning
- **Graceful fallback**: LLM automatically falls back to stub on errors

### AnomalyAgent Class
- Pipeline rolling z-score anomaly detection
- **Dual processing modes**: Stub (keyword) or LLM (intelligent)
- Natural language query understanding
- Detailed result formatting and evidence collection

### NewsAgent Class  
- News feed analysis and timeline storytelling
- **Interactive dashboard integration**: Launch/control story dashboard
- **Causal inference**: Correlation analysis between news events and operational changes
- **Entity analysis**: News coverage analysis for pipeline companies
- **Timeline correlation**: Temporal pattern analysis across entities

### BasicDataExplorationAgent Class
- Basic data profiling and schema analysis
- **Data quality assessment**: Missing data patterns, completeness scores, duplicate detection
- **Statistical summaries**: Basic statistics for numeric columns, value ranges, distributions
- **Entity counting**: Unique entity analysis, consolidation ratios, top values by frequency
- **Simple aggregations**: Dimensional aggregations without complex analytics

### Supported Queries

**AnomalyAgent:**
- "Find anomalies in the pipeline data"
- "Are there any unusual patterns?"
- "Detect outliers in gas flow"
- Any query containing anomaly-related keywords

**NewsAgent:**
- "Launch the story dashboard"
- "Analyze news for [entity name]"
- "Find causal relationships between news and operations"
- "Show entity news ranking"
- "Analyze timeline correlations"
- Any query about news, causality, or dashboard visualization

**BasicDataExplorationAgent:**
- "What columns are in the dataset?"
- "Check data quality of the dataset"
- "How many unique pipelines are there?"
- "Show me basic statistics"
- "Aggregate data by state"
- "Which columns have missing data?"
- "What are the data types?"
- Any basic data profiling or schema exploration query

**LLM mode**: More sophisticated natural language understanding for all agents

## Results

The agent successfully processes 22M+ rows of pipeline data and identifies:
- **3,751 anomalies** across **155 pipelines**
- **1.79% anomaly rate** using 3σ threshold
- **155 visualization charts** for pipelines with anomalies
- Top anomalous pipelines with detailed statistics

## Tool Integration

**AnomalyAgent** integrates with `src/anomaly_detection/pipeline_rolling_zscore.py`:
- Executes rolling z-score analysis (30-day window)
- Processes results and generates summaries
- Creates visualizations for anomalous pipelines
- Saves results to CSV format

**NewsAgent** integrates with `src/news_search/run_dashboard.py`:
- Launches interactive Dash dashboard for timeline storytelling
- Loads and analyzes news data from `results/news_search/canonical_entities/`
- Integrates operational data from `data_transformed/canonical_dataset.parquet`
- Performs causal inference between news events and operational changes
- Provides entity ranking and timeline correlation analysis

## Configuration

### API Key Setup (for LLM mode)
Place your OpenAI API key in `api_keys.env`:
```bash
export OPENAI_API_KEY="sk-your-actual-key-here"
```

### Processing Modes
- **Stub Mode** (Default): Fast, reliable keyword matching
- **LLM Mode**: Intelligent natural language understanding via OpenAI
- **Automatic Fallback**: LLM failures gracefully fall back to stub processing

## Results

The agent successfully processes 22M+ rows of pipeline data and identifies:
- **3,751 anomalies** across **155 pipelines** 
- **1.79% anomaly rate** using 3σ threshold
- **155 visualization charts** for pipelines with anomalies
- **Method tracking**: Shows which processing method was used

## Next Steps

This foundation supports adding additional tools:
- Pattern recognition algorithms
- Causal hypothesis testing  
- Temporal trend analysis
- Geographic analysis tools
- Additional LLM providers (Anthropic Claude, etc.)
