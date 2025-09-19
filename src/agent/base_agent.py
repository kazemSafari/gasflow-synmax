"""
Base Agent Class

Clean, minimal base class for natural language data analysis with dependency injection.
Completely independent implementation with built-in data loading and configurable query processing.
"""

import os
import sys
from typing import Dict, Any, Optional, List
from pathlib import Path

# Data handling imports
import polars as pl

# Try to import DuckDB for better SQL performance
try:
    import duckdb
    DUCKDB_AVAILABLE = True
except ImportError:
    DUCKDB_AVAILABLE = False
    duckdb = None

# Import query processor interface
from .query_processor import QueryProcessor


class BaseAgent:
    """
    Base agent for natural language data analysis with dependency injection.
    
    Provides:
    - Built-in data loading and access
    - Configurable query processing (stub or LLM)
    - Tool registration and execution framework
    """
    
    def __init__(self, query_processor: QueryProcessor, data_path: str = "data_transformed/canonical_dataset.parquet"):
        """
        Initialize the base agent with query processor and data path.
        
        Args:
            query_processor: Strategy for processing natural language queries
            data_path: Path to the dataset file
        """
        self.query_processor = query_processor
        self.data_path = data_path
        self._df: Optional[pl.DataFrame] = None
        self._dataset_card: Optional[Dict[str, Any]] = None
        self.tools: Dict[str, Any] = {}
        self.initialized = False
    
    def load_data(self) -> pl.DataFrame:
        """Load the Parquet file into memory."""
        if not os.path.exists(self.data_path):
            raise FileNotFoundError(f"Data file not found: {self.data_path}")

        print(f"Loading data from {self.data_path}...")
        try:
            # Fast path: Polars native reader
            self._df = pl.read_parquet(self.data_path)
        except Exception as e:
            # Fallback: use PyArrow to read, then convert to Polars
            print(f"Polars read_parquet failed: {e}")
            print("Falling back to PyArrow → Polars conversion...")
            try:
                import pyarrow.parquet as pq  # type: ignore
                table = pq.read_table(self.data_path)
                self._df = pl.from_arrow(table)
            except Exception as e2:
                raise RuntimeError(f"Failed to load parquet via Polars and PyArrow: {e} | fallback error: {e2}")

        print(f"Loaded {len(self._df):,} rows, {len(self._df.columns)} columns")
        return self._df

    def get_dataset_card(self) -> Dict[str, Any]:
        """Generate a dataset card with schema and metadata."""
        if self._dataset_card is not None:
            return self._dataset_card

        if self._df is None:
            self.load_data()

        # Basic schema information
        columns = self._df.columns
        dtypes = {col: str(dtype) for col, dtype in self._df.schema.items()}

        # Data quality metrics
        null_counts_df = self._df.null_count()
        null_percentages = {}
        null_counts = {}
        for col in self._df.columns:
            count = null_counts_df[col].item()
            null_counts[col] = count
            null_percentages[col] = (count / len(self._df)) * 100 if len(self._df) > 0 else 0

        # Basic statistics for numeric columns
        numeric_stats = {}
        for col, dtype in self._df.schema.items():
            if dtype in [pl.Int64, pl.Float64]:
                try:
                    stats = self._df.select([
                        pl.col(col).min().alias('min'),
                        pl.col(col).max().alias('max'),
                        pl.col(col).mean().alias('mean'),
                        pl.col(col).std().alias('std')
                    ])
                    numeric_stats[col] = {
                        'min': stats['min'].item(),
                        'max': stats['max'].item(),
                        'mean': stats['mean'].item(),
                        'std': stats['std'].item()
                    }
                except:
                    pass

        self._dataset_card = {
            'columns': columns,
            'dtypes': dtypes,
            'row_count': len(self._df),
            'null_counts': dict(null_counts),
            'null_percentages': null_percentages,
            'numeric_stats': numeric_stats,
            'description': 'Natural gas pipeline operations dataset with daily scheduled quantities by location and pipeline'
        }

        return self._dataset_card

    def initialize(self) -> bool:
        """
        Initialize the agent by loading data and preparing tools.
        
        Returns:
            bool: True if initialization successful
        """
        try:
            # Load the dataset
            df = self.load_data()
            self._dataset_card = self.get_dataset_card()
            
            print(f"✅ Agent initialized with {len(df):,} rows of pipeline data")
            print(f"📊 Available columns: {', '.join(df.columns[:5])}{'...' if len(df.columns) > 5 else ''}")
            
            self.initialized = True
            return True
            
        except Exception as e:
            print(f"❌ Agent initialization failed: {e}")
            return False
    
    def register_tool(self, name: str, tool_func, description: str):
        """
        Register a tool that the agent can use.
        
        Args:
            name: Tool identifier
            tool_func: Function to execute the tool
            description: Human-readable description of what the tool does
        """
        self.tools[name] = {
            'function': tool_func,
            'description': description
        }
        print(f"🔧 Registered tool: {name}")
    
    def list_tools(self) -> List[str]:
        """List all registered tools."""
        return list(self.tools.keys())
    
    def get_tool_description(self, tool_name: str) -> Optional[str]:
        """Get description of a specific tool."""
        return self.tools.get(tool_name, {}).get('description')
    
    def query(self, question: str) -> Dict[str, Any]:
        """
        Process a natural language question using the configured query processor.
        
        Args:
            question: Natural language question about the data
            
        Returns:
            Dict containing response, evidence, and metadata
        """
        if not self.initialized:
            return {
                "response": "❌ Agent not initialized. Please call initialize() first.",
                "evidence": {},
                "status": "error"
            }
        
        try:
            # Use query processor to understand the question
            processing_result = self.query_processor.process(question, self.tools, self._dataset_card)
            
            # Execute tool if one was selected
            if processing_result.get("tool_to_execute"):
                # Extract parameters from processing result
                tool_params = processing_result.get("parameters", {})
                tool_result = self.execute_tool(processing_result["tool_to_execute"], **tool_params)
                
                if tool_result["status"] == "success":
                    return {
                        "response": "✅ Query processed successfully",
                        "processing": processing_result,
                        "tool_result": tool_result["result"],
                        "evidence": {
                            "method": processing_result.get("method", "unknown"),
                            "confidence": processing_result.get("confidence", 0.0),
                            "reasoning": processing_result.get("reasoning", ""),
                            "tool_used": processing_result["tool_to_execute"]
                        },
                        "status": "success"
                    }
                else:
                    return {
                        "response": f"❌ Tool execution failed: {tool_result.get('error', 'Unknown error')}",
                        "processing": processing_result,
                        "evidence": {"tool_error": tool_result.get("error")},
                        "status": "error"
                    }
            else:
                # No tool selected - provide help or general response
                return {
                    "response": "ℹ️ No specific analysis tool matched your query",
                    "processing": processing_result,
                    "evidence": {
                        "method": processing_result.get("method", "unknown"),
                        "confidence": processing_result.get("confidence", 0.0),
                        "reasoning": processing_result.get("reasoning", ""),
                        "available_tools": list(self.tools.keys())
                    },
                    "status": "info"
                }
                
        except Exception as e:
            return {
                "response": f"❌ Query processing failed: {str(e)}",
                "evidence": {"error": str(e)},
                "status": "error"
            }
    
    def execute_tool(self, tool_name: str, **kwargs) -> Dict[str, Any]:
        """
        Execute a registered tool.
        
        Args:
            tool_name: Name of the tool to execute
            **kwargs: Arguments to pass to the tool
            
        Returns:
            Dict containing tool results and metadata
        """
        if tool_name not in self.tools:
            return {
                "response": f"❌ Tool '{tool_name}' not found",
                "available_tools": list(self.tools.keys()),
                "status": "error"
            }
        
        try:
            tool_func = self.tools[tool_name]['function']
            result = tool_func(**kwargs)
            
            return {
                "response": f"✅ Tool '{tool_name}' executed successfully",
                "result": result,
                "tool_used": tool_name,
                "status": "success"
            }
            
        except Exception as e:
            return {
                "response": f"❌ Tool '{tool_name}' execution failed: {str(e)}",
                "error": str(e),
                "tool_used": tool_name,
                "status": "error"
            }
