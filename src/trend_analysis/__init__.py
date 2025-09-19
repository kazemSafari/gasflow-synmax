"""
Trend Analysis Module
Natural Gas Pipeline Data - Comprehensive Trend Analysis System

This module provides comprehensive trend analysis capabilities for natural gas pipeline netflow data,
including long-term trends, seasonal patterns, volatility analysis, and statistical decomposition.

Modules:
- core_analyzer: Main trend analysis engine
- pipeline_profiler: Individual pipeline analysis
- trend_metrics: Statistical trend calculations
- visualizations: Comprehensive plotting suite
- dashboard: Interactive dashboard interface
"""

from .core_analyzer import TrendAnalyzer
from .pipeline_profiler import PipelineProfiler
from .trend_metrics import TrendMetrics
from .visualizations import TrendVisualizer

__version__ = "1.0.0"
__author__ = "Data Analysis System"

__all__ = [
    "TrendAnalyzer",
    "PipelineProfiler", 
    "TrendMetrics",
    "TrendVisualizer"
]
