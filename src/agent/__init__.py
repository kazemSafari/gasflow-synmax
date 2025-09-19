"""
Agent module for natural language data analysis.
Provides clean, simple interfaces for tool-based data analysis.
"""

from .base_agent import BaseAgent
from .anomaly_agent import AnomalyAgent
from .news_agent import NewsAgent
from .trend_agent import TrendAgent
from .query_processor import StubQueryProcessor, LLMQueryProcessor

__all__ = [
    'BaseAgent',
    'AnomalyAgent', 
    'NewsAgent',
    'TrendAgent',
    'StubQueryProcessor',
    'LLMQueryProcessor'
]
