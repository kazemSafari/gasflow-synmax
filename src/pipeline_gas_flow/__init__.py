"""
Pipeline Dashboard Module
🧘‍♀️ Self-contained visualization generators for natural gas pipeline analysis

This module contains exact copies of working code from the EDA phases that generate
specific visualizations, making them available for dashboard integration.

Modules:
- transaction_flow_charts: Receipt vs Delivery analysis (flow_category_cross_analysis.png)
- network_analysis_charts: Network topology visualization (network_analysis_summary.png)  
- geographic_charts: Geographic distribution analysis (geographic_analysis.png)
- regional_map_generator: USA regional mapping (usa_regional_map.html)
- gas_flow_maps: Interactive gas flow visualizations
- bar_chart_generators: Historical bar chart recreations
"""

from .analysis_charts import generate_all_analysis_charts
from .interactive_maps import generate_all_interactive_maps

__all__ = [
    'generate_all_analysis_charts',
    'generate_all_interactive_maps'
]

__version__ = "1.0.0"
