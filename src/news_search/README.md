# News Search Dashboard (📰)

🧘‍♀️ **Interactive timeline storytelling with log-transformed metrics and news event annotations**

## Purpose

Timeline storytelling dashboard combining pipeline operational data with news incident tracking:
- **Mathematical Stability**: Log-transformed net flow and scheduled quantity metrics
- **News Integration**: Real-time incident search with entity-resolved news database  
- **Timeline Storytelling**: Chronological visualization of operational data + news events
- **Standardized Interface**: Uses `run_dashboard.py` pattern for consistency

## Components

**Dashboard System**:
- `run_dashboard.py` – **Main dashboard entry point** (standardized interface)
- `test_story_integration.py` – Dashboard integration testing

**News Search System**:
- `canonical_news_search.py` – Entity-driven news search (writes to `KEEP/news_search/`)  
- `search_incidents.py` – Base search functionality
- `enhanced_incident_search.py` – Expanded semantic search  
- `pipeline_incident_tracker.py` – Incident tracking over time

## Dashboard Features

**Interactive Timeline Visualization**:
- **Single Figure Design**: 3 line plots combined (Net Flow + Scheduled Quantity + Transaction Count)
- **Log-Transformed Metrics**: Mathematical stability using `log_transform()` from `utils.formulas`
- **News Annotations**: 📰 markers positioned on timeline with hover details
- **Entity Selection**: Dropdown with 27 entities ranked by news volume

## Usage

### Launch Dashboard (Recommended)

**Via LLM Agent:**
```bash  
# Natural language dashboard launch
python main.py --agent news --query "Launch the story dashboard"
```

**Direct Launch:**
```bash
# Standardized dashboard interface
python src/news_search/run_dashboard.py  
# → Dashboard available at http://127.0.0.1:8050
```

### News Search System

**Entity-driven search:**
```bash
# Search pipeline entities for news incidents  
./scripts/run_canonical_news_search.sh --limit-entities 50

# Or direct Python execution
python -m src.news_search.canonical_news_search --since 2022-01-01 --max-workers 16 --max-per-entity 20
```

**Outputs:**
- `KEEP/news_search/canonical_entities/<entity_slug>/news.jsonl` (deduped, ≤20 per entity)
- `KEEP/news_search/canonical_entities/index.csv` (27 entities with news)

## Mathematical Transformations  

**Log-transformed metrics ensure stability with extreme pipeline values:**
```python  
# Applied to net flow and scheduled quantity
log_net_flow = log_transform(net_flow)           # sign(x) * log(1 + abs(x))
log_scheduled = log_transform(scheduled_quantity) # Handles negative flows properly
```

**Benefits:**
- **Extreme Value Handling**: Compresses large volumes while preserving sign
- **Visual Clarity**: Better chart readability across different scales  
- **Mathematical Stability**: Prevents visualization artifacts from outliers

## Agent Integration

Seamlessly integrates with LLM agent system:
- **Agent**: `news`
- **Natural Query**: *"Launch the story dashboard"*  
- **Intent Recognition**: 100% success rate for dashboard launch
- **Tool**: `launch_story_dashboard`  
- **Result**: Timeline dashboard at http://127.0.0.1:8050

## News Database Structure

**Entity-resolved news storage in KEEP/news_search/:**
- **27 entities** with news coverage since 2022
- **Deduped articles** (≤20 per entity) with title, content, URL, date  
- **Canonical mapping** links news entities to operational pipeline data
- **Indexed search** for fast entity lookup and timeline correlation

**Top entities by news volume:**
1. Southern California Gas Company (100 articles)
2. Kinder Morgan companies (multiple entities)  
3. Enbridge systems (cross-border pipelines)

Perfect for investigating pipeline incidents, regulatory changes, and operational disruptions through the timeline storytelling interface.
- **Daily Aggregation**: News dates matched to operational days
- **Netflow Focus**: Simple netflow analysis with scheduled quantities and transaction counts

Dashboard Components:
- 🎯 **Entity Selector**: Dropdown ranked by news volume (Southern California Gas first with 100 articles)
- 📈 **Dual Timeline**: Net flow + transaction volume with news event annotations (📰 markers)
- 📊 **Summary Cards**: News count, operational days, average metrics
- 📰 **News Table**: Recent news events with dates, titles, sources

Data Integration: 27 entities with news results from `canonical_entities/` + operational data from `data_transformed/canonical_dataset.parquet`

Access: http://localhost:8050 (starts automatically)

## 🤖 Agent Integration

The news search and story dashboard are integrated with the **NewsAgent** (`src/agent/news_agent.py`) for programmatic access and automated analysis.

**Agent Features:**
- ✅ **Programmatic Dashboard Launch**: Start/stop dashboard via agent commands
- ✅ **Entity Analysis**: Automated news analysis for any pipeline entity  
- ✅ **Causal Inference**: Correlation analysis between news events and operational changes
- ✅ **Timeline Correlation**: Temporal pattern analysis across entities
- ✅ **Entity Ranking**: Impact scoring based on news volume and operational metrics

**Agent Usage:**
```bash
# Run news agent in stub mode
python -m src.agent.news_agent

# Run news agent in LLM mode  
USE_LLM=true python -m src.agent.news_agent
```

**Agent Queries:**
- "Launch the story dashboard"
- "Analyze news for Southern California Gas Company"
- "Find causal relationships between news and operations"
- "Show entity news ranking"
- "Analyze timeline correlations"

**Integration API:**
The `PipelineStoryDashboard` class provides programmatic access for agents:
- `load_entity_news(entity, slug)` - Load news data
- `get_entity_operational_data(entity)` - Load operational metrics  
- `create_story_timeline(entity, slug)` - Generate visualizations
