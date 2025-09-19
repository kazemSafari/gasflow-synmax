#!/usr/bin/env python3
"""
Query Processor Classes

Abstract interface and implementations for processing natural language queries.
Supports both stub (keyword-based) and LLM-based query processing.

Follows modular design with dependency injection for easy switching between modes.
"""

import os
from abc import ABC, abstractmethod
from typing import Dict, Any, List
from pathlib import Path


class QueryProcessor(ABC):
    """
    Abstract base class for query processing.
    
    Defines the interface for converting natural language questions into
    structured responses and tool executions.
    """
    
    @abstractmethod
    def process(self, question: str, tools: Dict[str, Any], dataset_card: Dict[str, Any]) -> Dict[str, Any]:
        """
        Process a natural language question.
        
        Args:
            question: Natural language question from user
            tools: Available tools that can be executed
            dataset_card: Information about the dataset
            
        Returns:
            Dict containing response, evidence, and execution plan
        """
        pass


class StubQueryProcessor(QueryProcessor):
    """
    Simple keyword-based query processor.
    
    Uses basic pattern matching to detect query intent and trigger appropriate tools.
    Fast and reliable for well-defined use cases.
    """
    
    def __init__(self):
        """Initialize the stub processor with keyword patterns."""
        self.anomaly_keywords = [
            "anomaly", "anomalies", "outlier", "outliers", "unusual", "abnormal",
            "deviation", "spike", "drop", "irregular", "strange", "detect"
        ]
        
        self.yearly_keywords = [
            "year", "yearly", "annual", "annually", "by year", "per year",
            "across years", "temporal", "time", "historical", "trend"
        ]
        
        self.pipeline_keywords = [
            "pipeline", "pipelines", "company", "companies", "operator", "operators"
        ]
        
        # News-related keywords  
        self.news_keywords = [
            "news", "article", "articles", "media", "press", "report", "reports",
            "coverage", "story", "stories", "publication", "journalism"
        ]
        
        self.dashboard_keywords = [
            "dashboard", "launch", "start", "show", "display", "visualize", "visualization",
            "timeline", "story", "interactive", "web", "browser"
        ]
        
        self.causal_keywords = [
            "causal", "causality", "cause", "effect", "correlation", "correlate",
            "relationship", "relationships", "inference", "impact", "influence"
        ]
        
        self.entity_keywords = [
            "entity", "entities", "ranking", "rank", "company", "companies", 
            "analyze", "analysis", "southern california", "northern border"
        ]
        
        # Trend analysis keywords
        self.trend_keywords = [
            "trend", "trends", "trending", "pattern", "patterns", "seasonal", "seasonality",
            "growth", "decline", "increasing", "decreasing", "moving average", "volatility",
            "decomposition", "forecast", "forecasting", "netflow", "flow", "volume",
            "pipeline", "pipelines", "temporal", "time series", "analysis", "analyze"
        ]
        
        self.trend_dashboard_keywords = [
            "trend dashboard", "trend analysis", "pipeline trends", "netflow analysis",
            "flow analysis", "volume trends", "pipeline dashboard", "trend visualization",
            "temporal analysis", "time series dashboard", "moving averages", "volatility analysis"
        ]
        
        # Clustering analysis keywords
        self.clustering_keywords = [
            "cluster", "clusters", "clustering", "behavioral", "behavior", "group", "groups",
            "grouping", "k-means", "kmeans", "pca", "principal component", "behavioral analysis",
            "feature distribution", "shap", "explainability", "violin plot", "behavioral grouping"
        ]
        
        self.clustering_dashboard_keywords = [
            "clustering dashboard", "cluster dashboard", "behavioral analysis", "behavioral dashboard",
            "clustering analysis", "cluster analysis", "pipeline clusters", "behavioral clusters",
            "clustering visualization", "cluster visualization", "pca dashboard", "behavioral grouping"
        ]
        
        # Gas flow dashboard keywords
        self.gas_flow_keywords = [
            "gas flow", "gas flow dashboard", "gas flow dash app", "pipeline gas flow", 
            "flow visualization", "flow dashboard", "gas flow analysis", "pipeline flow",
            "gas flow patterns", "flow mapping", "gas flow interactive", "flow charts",
            "pipeline visualization", "gas delivery", "gas receipt", "net flow",
            "gas flow netflow", "pipeline dash", "gas pipeline dashboard"
        ]
        
        self.gas_flow_dashboard_keywords = [
            "gas flow dashboard", "gas flow dash app", "pipeline gas flow dashboard",
            "gas flow visualization", "gas flow analysis dashboard", "pipeline flow dashboard",
            "gas flow interactive dashboard", "pipeline gas visualization", "gas flow charts",
            "pipeline flow analysis", "gas flow mapping", "flow pattern dashboard"
        ]
        
        # Basic data exploration keywords
        self.schema_keywords = [
            "schema", "columns", "column", "structure", "types", "data types", 
            "analyze schema", "show schema", "dataset schema", "column info",
            "column information", "data structure", "show columns", "column analysis"
        ]
        
        self.quality_keywords = [
            "quality", "missing", "duplicate", "duplicates", "completeness", "complete",
            "data quality", "missing data", "missing values", "check quality",
            "quality check", "find duplicates", "detect duplicates", "analyze missing"
        ]
        
        self.statistics_keywords = [
            "statistics", "stats", "statistical", "numeric", "ranges", "mean", "median",
            "basic stats", "compute stats", "statistical analysis", "numeric analysis",
            "value ranges", "summary stats", "calculate stats", "statistical measures"
        ]
        
        self.entity_keywords_basic = [
            "entities", "entity", "unique", "count", "top values", "consolidation", 
            "unique entities", "count entities", "entity analysis", "unique values",
            "entity counting", "consolidation analysis", "unique count", "entity consolidation"
        ]
        
        self.aggregation_keywords = [
            "aggregate", "group", "total", "sum", "aggregation", "group by",
            "aggregate by", "compute totals", "calculate totals", "dimensional aggregation",
            "group data", "aggregate data", "summarize", "grouping"
        ]
    
    def process(self, question: str, tools: Dict[str, Any], dataset_card: Dict[str, Any]) -> Dict[str, Any]:
        """
        Process question using keyword matching.
        
        Args:
            question: User's natural language question
            tools: Available tools dictionary
            dataset_card: Dataset information
            
        Returns:
            Processing result with intent detection and tool selection
        """
        question_lower = question.lower()
        
        # Detect gas flow dashboard queries first (most specific)  
        if self.is_gas_flow_query(question_lower):
            tool_to_use = self.select_gas_flow_tool(question_lower)
            
            return {
                "intent": "gas_flow_visualization",
                "confidence": 0.9,
                "tool_to_execute": tool_to_use,
                "reasoning": f"Detected gas flow keywords: {self.get_matching_gas_flow_keywords(question_lower)}. Selected {tool_to_use} based on context.",
                "method": "keyword_matching"
            }
        
        # Detect clustering analysis queries second (most specific)
        if self.is_clustering_query(question_lower):
            tool_to_use = self.select_clustering_tool(question_lower)
            
            return {
                "intent": "clustering_analysis",
                "confidence": 0.9,
                "tool_to_execute": tool_to_use,
                "reasoning": f"Detected clustering keywords: {self.get_matching_clustering_keywords(question_lower)}. Selected {tool_to_use} based on context.",
                "method": "keyword_matching"
            }
        
        # Detect anomaly queries (high priority - specific keywords)
        if self.is_anomaly_query(question_lower):
            # Decide between pipeline and yearly detection
            tool_to_use = self.select_anomaly_tool(question_lower)
            
            return {
                "intent": "anomaly_detection",
                "confidence": 0.9,
                "tool_to_execute": tool_to_use,
                "reasoning": f"Detected anomaly keywords: {self.get_matching_keywords(question_lower)}. Selected {tool_to_use} based on context.",
                "method": "keyword_matching"
            }

        # Detect trend analysis queries (lower priority - broader keywords)
        if self.is_trend_query(question_lower):
            tool_to_use = self.select_trend_tool(question_lower)
            
            return {
                "intent": "trend_analysis",
                "confidence": 0.9,
                "tool_to_execute": tool_to_use,
                "reasoning": f"Detected trend keywords: {self.get_matching_trend_keywords(question_lower)}. Selected {tool_to_use} based on context.",
                "method": "keyword_matching"
            }
        
        # Detect news/dashboard queries
        if self.is_news_query(question_lower):
            tool_to_use = self.select_news_tool(question_lower)
            
            return {
                "intent": "news_analysis",
                "confidence": 0.9,
                "tool_to_execute": tool_to_use,
                "reasoning": f"Detected news keywords: {self.get_matching_news_keywords(question_lower)}. Selected {tool_to_use} based on context.",
                "method": "keyword_matching"
            }
        
        # Detect basic data exploration queries
        if self.is_basic_exploration_query(question_lower):
            tool_to_use = self.select_basic_exploration_tool(question_lower)
            
            return {
                "intent": "basic_data_exploration", 
                "confidence": 0.9,
                "tool_to_execute": tool_to_use,
                "reasoning": f"Detected basic exploration keywords: {self.get_matching_exploration_keywords(question_lower)}. Selected {tool_to_use} based on context.",
                "method": "keyword_matching"
            }
        
        # Default response for non-matching queries
        return {
            "intent": "unknown",
            "confidence": 0.0,
            "tool_to_execute": None,
            "reasoning": "No matching keywords found for available tools",
            "method": "keyword_matching"
        }
    
    def is_anomaly_query(self, question_lower: str) -> bool:
        """Check if question contains anomaly-related keywords."""
        return any(keyword in question_lower for keyword in self.anomaly_keywords)
    
    def get_matching_keywords(self, question_lower: str) -> List[str]:
        """Get list of matching anomaly keywords."""
        return [kw for kw in self.anomaly_keywords if kw in question_lower]
    
    def is_news_query(self, question_lower: str) -> bool:
        """Check if question contains news-related keywords."""
        return any(keyword in question_lower for keyword in 
                  self.news_keywords + self.dashboard_keywords + self.causal_keywords + self.entity_keywords)
    
    def get_matching_news_keywords(self, question_lower: str) -> List[str]:
        """Get list of news keywords that matched in the question."""
        matches = []
        all_news_keywords = self.news_keywords + self.dashboard_keywords + self.causal_keywords + self.entity_keywords
        for keyword in all_news_keywords:
            if keyword in question_lower:
                matches.append(keyword)
        return matches
    
    def select_news_tool(self, question_lower: str) -> str:
        """Select appropriate news tool based on question content."""
        # Dashboard-related queries
        if any(keyword in question_lower for keyword in self.dashboard_keywords):
            return "launch_story_dashboard"
        
        
        # Default to dashboard launch for general news queries
        return "launch_story_dashboard"
    
    def is_clustering_query(self, question_lower: str) -> bool:
        """Check if question is related to clustering analysis."""
        # Check for specific clustering dashboard phrases first
        for phrase in self.clustering_dashboard_keywords:
            if phrase in question_lower:
                return True
        
        # Check for general clustering keywords
        clustering_matches = sum(1 for kw in self.clustering_keywords if kw in question_lower)
        dashboard_matches = sum(1 for kw in self.dashboard_keywords if kw in question_lower)
        
        # Clustering query if: clustering keywords present, or dashboard + clustering-related keywords
        if clustering_matches >= 1:
            return True
        if dashboard_matches >= 1 and any(kw in question_lower for kw in ["cluster", "behavioral", "group", "pca"]):
            return True
            
        return False
    
    def get_matching_clustering_keywords(self, question_lower: str) -> List[str]:
        """Get list of clustering keywords that matched in the question."""
        matches = []
        all_clustering_keywords = self.clustering_keywords + self.clustering_dashboard_keywords
        for keyword in all_clustering_keywords:
            if keyword in question_lower:
                matches.append(keyword)

        return matches
    
    def select_clustering_tool(self, question_lower: str) -> str:
        """Select appropriate clustering tool based on question content."""
        # Clustering analysis always goes to dashboard
        return "launch_clustering_dashboard"
    
    def is_trend_query(self, question_lower: str) -> bool:
        """Check if question contains trend analysis keywords."""
        return any(keyword in question_lower for keyword in 
                  self.trend_keywords + self.trend_dashboard_keywords)
    
    def get_matching_trend_keywords(self, question_lower: str) -> List[str]:
        """Get list of trend keywords that matched in the question."""
        matches = []
        all_trend_keywords = self.trend_keywords + self.trend_dashboard_keywords
        for keyword in all_trend_keywords:
            if keyword in question_lower:
                matches.append(keyword)
        return matches
    
    def select_trend_tool(self, question_lower: str) -> str:
        """Select appropriate trend tool based on question content."""
        # Dashboard-related queries (trend analysis always goes to dashboard)
        return "launch_trend_dashboard"
    
    def select_anomaly_tool(self, question_lower: str) -> str:
        """
        Select appropriate anomaly detection tool based on question content.
        
        Args:
            question_lower: Lowercase question text
            
        Returns:
            Tool name to execute
        """
        # Check for yearly/temporal indicators
        yearly_score = sum(1 for kw in self.yearly_keywords if kw in question_lower)
        pipeline_score = sum(1 for kw in self.pipeline_keywords if kw in question_lower)
        
        # If yearly keywords are present, use yearly detection
        if yearly_score > 0:
            return "yearly_anomaly_detection"
        
        # If pipeline-specific keywords are present, use pipeline detection  
        if pipeline_score > 0:
            return "pipeline_rolling_zscore"
        
        # Default to pipeline detection for general anomaly queries
        return "pipeline_rolling_zscore"
    
    def is_gas_flow_query(self, question_lower: str) -> bool:
        """Check if question is related to gas flow dashboard."""
        # Check for specific gas flow dashboard phrases first
        for phrase in self.gas_flow_dashboard_keywords:
            if phrase in question_lower:
                return True
        
        # Check for general gas flow keywords
        gas_flow_matches = sum(1 for kw in self.gas_flow_keywords if kw in question_lower)
        dashboard_matches = sum(1 for kw in self.dashboard_keywords if kw in question_lower)
        
        # Gas flow query if: gas flow keywords present, or dashboard + gas/flow keywords
        if gas_flow_matches >= 1:
            return True
        if dashboard_matches >= 1 and any(kw in question_lower for kw in ["gas", "flow", "pipeline", "netflow"]):
            return True
            
        return False
    
    def get_matching_gas_flow_keywords(self, question_lower: str) -> List[str]:
        """Get list of gas flow keywords that matched in the question."""
        matches = []
        all_gas_flow_keywords = self.gas_flow_keywords + self.gas_flow_dashboard_keywords
        for keyword in all_gas_flow_keywords:
            if keyword in question_lower:
                matches.append(keyword)
        return matches
    
    def select_gas_flow_tool(self, question_lower: str) -> str:
        """Select appropriate gas flow tool based on question content."""
        # Gas flow analysis always goes to dashboard
        return "launch_gas_flow_dashboard"
    
    def is_basic_exploration_query(self, question_lower: str) -> bool:
        """Check if question is related to basic data exploration."""
        all_exploration_keywords = (
            self.schema_keywords + self.quality_keywords + self.statistics_keywords + 
            self.entity_keywords_basic + self.aggregation_keywords
        )
        return any(keyword in question_lower for keyword in all_exploration_keywords)
    
    def get_matching_exploration_keywords(self, question_lower: str) -> List[str]:
        """Get list of basic exploration keywords that matched."""
        matches = []
        all_exploration_keywords = (
            self.schema_keywords + self.quality_keywords + self.statistics_keywords + 
            self.entity_keywords_basic + self.aggregation_keywords
        )
        for keyword in all_exploration_keywords:
            if keyword in question_lower:
                matches.append(keyword)
        return matches
    
    def select_basic_exploration_tool(self, question_lower: str) -> str:
        """Select appropriate basic exploration tool based on question content."""
        
        # Schema analysis
        if any(keyword in question_lower for keyword in self.schema_keywords):
            if any(word in question_lower for word in ["column info", "column information", "about", "details"]):
                return "get_column_info"
            elif any(word in question_lower for word in ["types", "data types"]):
                return "show_data_types"
            else:
                return "analyze_schema"
        
        # Data quality
        elif any(keyword in question_lower for keyword in self.quality_keywords):
            if any(word in question_lower for word in ["duplicate", "duplicates"]):
                return "find_duplicates"
            elif any(word in question_lower for word in ["missing"]):
                return "analyze_missing_data"
            else:
                return "check_data_quality"
        
        # Statistics
        elif any(keyword in question_lower for keyword in self.statistics_keywords):
            if any(word in question_lower for word in ["ranges", "range"]):
                return "get_value_ranges"
            else:
                return "compute_basic_stats"
        
        # Entity analysis
        elif any(keyword in question_lower for keyword in self.entity_keywords_basic):
            if any(word in question_lower for word in ["top values", "top", "frequent"]):
                return "get_top_values"
            elif any(word in question_lower for word in ["consolidation"]):
                return "analyze_consolidation"
            else:
                return "count_entities"
        
        # Aggregation
        elif any(keyword in question_lower for keyword in self.aggregation_keywords):
            if any(word in question_lower for word in ["total", "totals"]):
                return "compute_totals"
            elif any(word in question_lower for word in ["group by", "multiple"]):
                return "summarize_by_groups"
            else:
                return "aggregate_by_dimension"
        
        # Default to schema analysis
        return "analyze_schema"


class LLMQueryProcessor(QueryProcessor):
    """
    LLM-powered query processor using OpenAI API.
    
    Uses GPT models to understand natural language queries and plan appropriate
    tool executions with reasoning.
    """
    
    def __init__(self, api_key: str = None):
        """
        Initialize LLM processor with API credentials.
        
        Args:
            api_key: OpenAI API key (if None, loads from environment)
        """
        self.api_key = api_key or self.load_api_key()
        if not self.api_key:
            raise ValueError("OpenAI API key is required for LLM processor")
        
        # Import OpenAI client
        try:
            import openai
            self.client = openai.OpenAI(api_key=self.api_key)
        except ImportError:
            raise ImportError("openai package is required for LLM processor. Install with: pip install openai")
        except Exception as e:
            raise RuntimeError(f"Failed to initialize OpenAI client: {e}")
    
    def load_api_key(self) -> str:
        """Load OpenAI API key from environment or api_keys.env file."""
        # First try environment variable
        api_key = os.getenv("OPENAI_API_KEY")
        if api_key:
            return api_key
        
        # Try loading from api_keys.env file
        api_keys_file = Path(__file__).parent.parent.parent / "api_keys.env"
        if api_keys_file.exists():
            with open(api_keys_file, 'r') as f:
                for line in f:
                    if line.startswith('export OPENAI_API_KEY='):
                        # Extract the key from: export OPENAI_API_KEY="sk-..."
                        key_part = line.split('=', 1)[1].strip()
                        return key_part.strip('"').strip("'")
        
        return ""
    
    def process(self, question: str, tools: Dict[str, Any], dataset_card: Dict[str, Any]) -> Dict[str, Any]:
        """
        Process question using OpenAI LLM.
        
        Args:
            question: User's natural language question
            tools: Available tools dictionary  
            dataset_card: Dataset information
            
        Returns:
            Processing result with LLM reasoning and tool selection
        """
        try:
            # Prepare context for LLM
            tools_info = self.format_tools_for_llm(tools)
            dataset_info = self.format_dataset_for_llm(dataset_card)
            
            # Create system prompt
            system_prompt = self.create_system_prompt(tools_info, dataset_info)
            
            # Get LLM response
            response = self.client.chat.completions.create(
                model="gpt-3.5-turbo",
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": question}
                ],
                max_tokens=500,
                temperature=0.1
            )
            
            # Parse LLM response
            llm_response_text = response.choices[0].message.content
            print(f"🤖 LLM Raw Response: {llm_response_text}")
            
            parsed_result = self.parse_llm_response(llm_response_text, question)
            print(f"🧠 LLM Decision: {parsed_result}")
            
            return parsed_result
            
        except Exception as e:
            # Fail hard when LLM is explicitly requested
            error_msg = f"❌ LLM processing failed: {e}"
            print(error_msg)
            print("💥 No fallback - LLM mode was explicitly requested")
            raise RuntimeError(f"LLM query processing failed: {e}") from e
    
    def create_system_prompt(self, tools_info: str, dataset_info: str) -> str:
        """Create system prompt for LLM query processing."""
        return f"""You are a data analysis agent that helps users analyze natural gas pipeline data.

        **Available Tools:**
        {tools_info}

        **Dataset Information:**
        {dataset_info}

        **Your Task:**
        Analyze the user's question and determine:
        1. What is their intent? (anomaly_detection, pattern_analysis, news_analysis, dashboard_visualization, or unknown)
        2. Which tool should be executed? (or None if no tool matches)
        3. Confidence level (0.0 to 1.0)
        4. Brief reasoning for your decision

        **Response Format:**
        Return your analysis in this exact JSON format:
        {{
            "intent": "anomaly_detection|pattern_analysis|news_analysis|dashboard_visualization|unknown",
            "confidence": 0.0-1.0,
            "tool_to_execute": "tool_name_or_null",
            "reasoning": "brief explanation of your decision",
            "parameters": {{"rolling_window": 30}}
        }}
        
        **Parameter Extraction:**
        If the user mentions time windows (e.g., "7-day", "weekly", "monthly", "60 days"), 
        extract the appropriate rolling_window value:
        - "7 days" or "weekly" → rolling_window: 7
        - "30 days" or "monthly" → rolling_window: 30  
        - "60 days" or "2 months" → rolling_window: 60
        - Default if not specified → rolling_window: 30"""
    
    def format_tools_for_llm(self, tools: Dict[str, Any]) -> str:
        """Format available tools for LLM context."""
        if not tools:
            return "No tools available"
        
        formatted = []
        for name, info in tools.items():
            description = info.get('description', 'No description available')
            formatted.append(f"- {name}: {description}")
        
        return "\n        ".join(formatted)
    
    def format_dataset_for_llm(self, dataset_card: Dict[str, Any]) -> str:
        """Format dataset information for LLM context."""
        if not dataset_card:
            return "No dataset information available"
        
        rows = dataset_card.get('row_count', 'unknown')
        cols = len(dataset_card.get('columns', []))
        description = dataset_card.get('description', 'Gas pipeline operations dataset')
        
        return f"""
        - Rows: {rows:,} records
        - Columns: {cols} fields  
        - Description: {description}"""
    
    def parse_llm_response(self, response_text: str, original_question: str) -> Dict[str, Any]:
        """Parse LLM response into structured format."""
        try:
            import json
            
            # Try to extract JSON from response
            response_text = response_text.strip()
            if response_text.startswith('```json'):
                response_text = response_text.split('```json')[1].split('```')[0]
            elif response_text.startswith('```'):
                response_text = response_text.split('```')[1].split('```')[0]
            
            parsed = json.loads(response_text)
            
            # Validate required fields
            required_fields = ['intent', 'confidence', 'tool_to_execute', 'reasoning']
            for field in required_fields:
                if field not in parsed:
                    parsed[field] = None
            
            parsed['method'] = 'llm_processing'
            return parsed
            
        except (json.JSONDecodeError, IndexError) as e:
            # Fallback parsing if JSON fails
            return {
                "intent": "unknown",
                "confidence": 0.0,
                "tool_to_execute": None,
                "reasoning": f"Failed to parse LLM response: {str(e)}",
                "method": "llm_parsing_failed",
                "raw_response": response_text
            }


def main():
    """Main function for testing query processors."""
    print("🧪 Testing Query Processors...")
    
    # Mock tools and dataset
    mock_tools = {
        "pipeline_rolling_zscore": {
            "description": "Detect anomalies in pipeline daily net flows using rolling z-score analysis"
        }
    }
    
    mock_dataset = {
        "row_count": 22439278,
        "columns": ["pipeline_name", "loc_name", "eff_gas_day", "scheduled_quantity"],
        "description": "Natural gas pipeline operations dataset"
    }
    
    # Test queries
    test_queries = [
        "Find anomalies in the pipeline data",
        "What is the weather today?",
        "Are there any unusual patterns in gas flow?"
    ]
    
    # Test Stub Processor
    print("\n🎯 Testing StubQueryProcessor:")
    stub = StubQueryProcessor()
    
    for query in test_queries:
        result = stub.process(query, mock_tools, mock_dataset)
        print(f"  Query: '{query}'")
        print(f"  Intent: {result['intent']} (confidence: {result['confidence']})")
        print(f"  Tool: {result['tool_to_execute']}")
        print(f"  Reasoning: {result['reasoning']}")
        print()
    
    # Test LLM Processor (if API key available)
    print("\n🤖 Testing LLMQueryProcessor:")
    try:
        llm = LLMQueryProcessor()
        
        for query in test_queries[:1]:  # Test just one to avoid API costs
            result = llm.process(query, mock_tools, mock_dataset)
            print(f"  Query: '{query}'")
            print(f"  Intent: {result['intent']} (confidence: {result['confidence']})")
            print(f"  Tool: {result['tool_to_execute']}")
            print(f"  Reasoning: {result['reasoning']}")
            print(f"  Method: {result['method']}")
            print()
            
    except Exception as e:
        print(f"  ⚠️ LLM processor not available: {e}")


if __name__ == "__main__":
    main()
