#!/usr/bin/env python3
"""
Trend Analysis Runner
Main execution script for comprehensive natural gas pipeline trend analysis

This script orchestrates the complete trend analysis pipeline including:
- Data loading and preparation
- Top pipeline identification
- Multi-granularity trend analysis
- Statistical decomposition and modeling
- Comprehensive visualization generation
- Interactive dashboard creation
"""

import sys
import yaml
import json
import time
from pathlib import Path
from datetime import datetime
import pandas as pd
import warnings
warnings.filterwarnings('ignore')

# Add src to path for imports
sys.path.append(str(Path(__file__).parent.parent))

from utils.paths import get_repo_root, results_dir
from trend_analysis.core_analyzer import TrendAnalyzer
from trend_analysis.pipeline_profiler import PipelineProfiler
from trend_analysis.visualizations import TrendVisualizer


def main():
    """Main execution function."""
    print("🚀 Starting Natural Gas Pipeline Trend Analysis")
    print("=" * 70)
    
    start_time = time.time()
    
    try:
        # 1. Initialize analyzer
        print("🔧 Initializing trend analyzer...")
        analyzer = TrendAnalyzer()
        
        # 2. Run comprehensive analysis
        print("\n📊 Running comprehensive trend analysis...")
        results = analyzer.run_comprehensive_analysis()
        
        # 3. Create visualizations
        print("\n🎨 Creating comprehensive visualizations...")
        visualizer = TrendVisualizer(analyzer.config, analyzer.output_dir)
        
        # System-wide visualizations
        system_viz_files = visualizer.create_system_wide_visualizations(
            results['system_wide']
        )
        
        # Individual pipeline visualizations
        pipeline_viz_files = visualizer.create_individual_pipeline_visualizations(
            results['individual_pipelines']
        )
        
        # Comparative visualizations
        comparative_viz_files = visualizer.create_comparative_visualizations(results)
        
        # Dashboard summary
        dashboard_path = visualizer.create_dashboard_summary(results)
        
        # 4. Save comprehensive results
        print("\n💾 Saving comprehensive analysis results...")
        analyzer.save_results(results)
        
        # 5. Create detailed pipeline profiles
        print("\n🏭 Creating detailed pipeline profiles...")
        profiler = PipelineProfiler(analyzer.config)
        
        pipeline_profiles = {}
        for pipeline_name, pipeline_data in results['individual_pipelines'].items():
            profile = profiler.create_pipeline_profile(pipeline_name, pipeline_data)
            pipeline_profiles[pipeline_name] = profile
        
        # Save pipeline profiles
        profiles_output_dir = analyzer.output_dir / 'pipeline_profiles'
        profiles_output_dir.mkdir(parents=True, exist_ok=True)
        
        for pipeline_name, profile in pipeline_profiles.items():
            # Sanitize filename
            safe_name = "".join(c for c in pipeline_name if c.isalnum() or c in (' ', '-', '_')).strip()[:50]
            profile_file = profiles_output_dir / f"{safe_name}_profile.json"
            
            # Convert pandas objects to serializable format
            serializable_profile = _make_json_serializable(profile)
            
            with open(profile_file, 'w') as f:
                json.dump(serializable_profile, f, indent=2, default=str)
        
        # 6. Generate executive summary
        print("\n📋 Generating executive summary...")
        executive_summary = _generate_executive_summary(results, pipeline_profiles)
        
        summary_file = analyzer.output_dir / 'executive_summary.json'
        with open(summary_file, 'w') as f:
            json.dump(executive_summary, f, indent=2, default=str)
        
        # 7. Create README for results
        print("📄 Creating results documentation...")
        readme_content = _generate_results_readme(results, executive_summary, analyzer.output_dir)
        
        readme_file = analyzer.output_dir / 'README.md'
        with open(readme_file, 'w') as f:
            f.write(readme_content)
        
        # 8. Final summary
        end_time = time.time()
        execution_time = end_time - start_time
        
        print("\n" + "=" * 70)
        print("✅ TREND ANALYSIS COMPLETED SUCCESSFULLY!")
        print("=" * 70)
        print(f"⏱️  Execution time: {execution_time:.1f} seconds ({execution_time/60:.1f} minutes)")
        print(f"📁 Results directory: {analyzer.output_dir}")
        print(f"🏭 Pipelines analyzed: {len(results['individual_pipelines'])}")
        print(f"📊 System-wide plots: {len(system_viz_files.get('static', []) + system_viz_files.get('interactive', []))}")
        print(f"🎯 Pipeline plots: {len(pipeline_viz_files.get('static', []) + pipeline_viz_files.get('interactive', []))}")
        print(f"📈 Comparative plots: {len(comparative_viz_files.get('static', []) + comparative_viz_files.get('interactive', []))}")
        print(f"🌐 Dashboard: {dashboard_path}")
        print(f"📋 Executive summary: {summary_file}")
        print(f"📚 Documentation: {readme_file}")
        
        print("\n🚀 Key outputs generated:")
        print("   - System-wide trend analysis across multiple time granularities")
        print("   - Individual pipeline deep-dive profiles and analysis")
        print("   - Comparative cross-pipeline performance analysis")
        print("   - Static and interactive visualizations")
        print("   - Comprehensive HTML dashboard")
        print("   - Executive summary with key insights")
        print("   - Detailed pipeline profiles with operational metrics")
        
        return 0
        
    except Exception as e:
        print(f"\n❌ Analysis failed with error: {str(e)}")
        import traceback
        print("Full error traceback:")
        traceback.print_exc()
        return 1


def _make_json_serializable(obj):
    """Convert pandas objects to JSON-serializable format."""
    if isinstance(obj, dict):
        return {key: _make_json_serializable(value) for key, value in obj.items()}
    elif isinstance(obj, list):
        return [_make_json_serializable(item) for item in obj]
    elif isinstance(obj, pd.DataFrame):
        return obj.to_dict('records')
    elif isinstance(obj, pd.Series):
        return obj.to_dict()
    elif isinstance(obj, pd.Timestamp):
        return obj.isoformat()
    elif isinstance(obj, (pd.Int64Dtype, pd.Float64Dtype)) or pd.isna(obj):
        return None
    elif hasattr(obj, 'isoformat'):  # datetime objects
        return obj.isoformat()
    else:
        return obj


def _generate_executive_summary(results: dict, pipeline_profiles: dict) -> dict:
    """Generate executive summary of the analysis."""
    metadata = results.get('metadata', {})
    data_summary = metadata.get('data_summary', {})
    
    # Extract key metrics from system-wide analysis
    system_daily = results.get('system_wide', {}).get('daily', {})
    system_summary = system_daily.get('summary', {}).get('basic_stats', {}) if system_daily else {}
    
    # Extract top pipeline insights
    top_pipeline_insights = []
    for pipeline_name, profile in list(pipeline_profiles.items())[:5]:  # Top 5 insights
        metadata_profile = profile.get('metadata', {})
        volume_summary = metadata_profile.get('volume_summary', {})
        
        if volume_summary:
            top_pipeline_insights.append({
                'pipeline': pipeline_name,
                'total_netflow': volume_summary.get('total_netflow', 0),
                'avg_daily_netflow': volume_summary.get('avg_daily_netflow', 0),
                'total_transactions': volume_summary.get('total_transactions', 0),
                'coverage_ratio': metadata_profile.get('data_range', {}).get('coverage_ratio', 0)
            })
    
    # Calculate system-wide insights
    total_system_netflow = system_summary.get('mean', 0) if system_summary else 0
    system_volatility = system_summary.get('std', 0) if system_summary else 0
    
    executive_summary = {
        'analysis_metadata': {
            'generated_at': datetime.now().isoformat(),
            'analysis_period': data_summary.get('date_range', {}),
            'total_records_analyzed': data_summary.get('total_records', 0),
            'pipelines_analyzed': len(pipeline_profiles),
            'total_pipelines_in_system': data_summary.get('total_pipelines', 0)
        },
        'key_insights': {
            'system_wide': {
                'average_daily_netflow': total_system_netflow,
                'system_volatility': system_volatility,
                'stability_coefficient': abs(total_system_netflow) / system_volatility if system_volatility > 0 else float('inf')
            },
            'top_pipelines': top_pipeline_insights,
            'operational_patterns': {
                'analyzed_granularities': ['daily', 'weekly', 'monthly', 'quarterly', 'yearly'],
                'statistical_methods_applied': [
                    'moving_averages', 'seasonal_decomposition', 'volatility_analysis',
                    'growth_analysis', 'change_point_detection', 'trend_strength'
                ]
            }
        },
        'recommendations': [
            'Focus monitoring on pipelines with high volatility patterns',
            'Investigate seasonal patterns for capacity planning optimization',
            'Monitor change points for early detection of operational shifts',
            'Use trend analysis for predictive maintenance scheduling',
            'Implement real-time monitoring for pipelines showing anomalous patterns'
        ],
        'outputs_generated': {
            'static_visualizations': True,
            'interactive_dashboards': True,
            'pipeline_profiles': len(pipeline_profiles),
            'comparative_analysis': True,
            'executive_dashboard': True
        }
    }
    
    return executive_summary


def _generate_results_readme(results: dict, executive_summary: dict, output_dir: Path) -> str:
    """Generate comprehensive README for the results directory."""
    metadata = results.get('metadata', {})
    data_summary = metadata.get('data_summary', {})
    
    readme_content = f"""# Natural Gas Pipeline Trend Analysis Results

## Analysis Overview

This directory contains the comprehensive results from the natural gas pipeline trend analysis, including statistical analysis, visualizations, and detailed pipeline profiles.

**Generated:** {executive_summary['analysis_metadata']['generated_at']}  
**Analysis Period:** {data_summary.get('date_range', {}).get('start', 'N/A')} to {data_summary.get('date_range', {}).get('end', 'N/A')}  
**Total Records:** {data_summary.get('total_records', 0):,}  
**Pipelines Analyzed:** {executive_summary['analysis_metadata']['pipelines_analyzed']}  

## Directory Structure

```
results/trend_analysis/
├── dashboard_summary.html              # 🌐 Main interactive dashboard
├── executive_summary.json             # 📋 Key insights and recommendations
├── README.md                          # 📄 This documentation file
├── pipeline_rankings.csv              # 🏆 Pipeline performance rankings
├── 
├── system_wide/                       # 🌍 System-wide analysis results
│   ├── daily/                        
│   ├── weekly/                       
│   ├── monthly/                      
│   ├── quarterly/                    
│   └── yearly/                       
├── 
├── individual_pipelines/              # 🏭 Individual pipeline analysis
│   └── [pipeline_name]/              
│       ├── daily_data.csv            
│       ├── weekly_data.csv           
│       └── [granularity]_data.xlsx   
├── 
├── comparative/                       # 📊 Cross-pipeline comparisons
│   └── pipeline_comparison_summary.csv
├── 
├── pipeline_profiles/                 # 🔬 Detailed pipeline profiles
│   └── [pipeline_name]_profile.json  
├── 
├── static_plots/                      # 📈 Static visualizations (PNG)
│   ├── system_wide/                  
│   ├── individual_pipelines/         
│   └── comparative/                  
├── 
└── interactive_plots/                 # 🎮 Interactive visualizations (HTML)
    ├── system_wide/                  
    ├── individual_pipelines/         
    └── comparative/                  
```

## Key Analysis Components

### 🌍 System-Wide Analysis
- **Temporal Granularities:** Daily, Weekly, Monthly, Quarterly, Yearly
- **Statistical Methods:** Moving averages, seasonal decomposition, volatility analysis
- **Trend Detection:** Linear trends, change points, growth analysis
- **Seasonal Patterns:** Annual cycles, seasonal strength analysis

### 🏭 Individual Pipeline Analysis  
- **Top {len(data_summary.get('top_pipelines', []))} Pipelines** analyzed by volume
- **Operational Profiling:** Activity patterns, capacity utilization, performance metrics
- **Anomaly Detection:** Statistical outliers, operational issues, flow reversals
- **Trend Characterization:** Persistence, seasonality, volatility profiles

### 📊 Comparative Analysis
- **Cross-Pipeline Correlations:** Flow pattern similarities and differences
- **Performance Benchmarking:** Relative operational efficiency metrics
- **Market Structure Analysis:** Pipeline interconnectedness and relationships

## Statistical Methods Applied

| Method | Purpose | Output |
|--------|---------|---------|
| **Moving Averages** | Trend smoothing and signal detection | SMA, EMA, WMA with multiple windows |
| **Seasonal Decomposition** | Identify cyclical patterns | Trend, seasonal, residual components |
| **Volatility Analysis** | Measure flow stability | Rolling std, coefficient of variation |
| **Growth Analysis** | Detect expansion/contraction | YoY, MoM, CAGR calculations |
| **Change Point Detection** | Identify regime shifts | Statistical breakpoint identification |
| **Trend Strength** | Quantify trend significance | R-squared, Mann-Kendall tests |

## Key Insights

### System-Wide Patterns
- **Average Daily Netflow:** {executive_summary['key_insights']['system_wide'].get('average_daily_netflow', 'N/A'):,.0f} units
- **System Volatility:** {executive_summary['key_insights']['system_wide'].get('system_volatility', 'N/A'):,.0f} units
- **Stability Score:** {executive_summary['key_insights']['system_wide'].get('stability_coefficient', 'N/A'):.2f}

### Top Pipeline Performance
"""
    
    # Add top pipeline insights
    for i, pipeline_insight in enumerate(executive_summary['key_insights']['top_pipelines'][:5], 1):
        readme_content += f"""
**#{i}. {pipeline_insight['pipeline'][:60]}**  
- Total Netflow: {pipeline_insight.get('total_netflow', 0):,.0f} units  
- Avg Daily: {pipeline_insight.get('avg_daily_netflow', 0):,.0f} units  
- Transactions: {pipeline_insight.get('total_transactions', 0):,}  
- Coverage: {pipeline_insight.get('coverage_ratio', 0):.1%}
"""
    
    readme_content += f"""

## Visualization Outputs

### 📈 Static Visualizations (PNG)
- System-wide trend plots with statistical overlays
- Individual pipeline time series analysis
- Comparative performance charts
- Correlation heatmaps and scatter plots
- Seasonal decomposition visualizations

### 🎮 Interactive Dashboards (HTML)
- Drill-down pipeline explorer
- Multi-granularity time series plots
- Interactive correlation analysis
- Dynamic filtering and comparison tools
- Hover-enabled data exploration

## Usage Instructions

### 🌐 Main Dashboard
Open `dashboard_summary.html` in a web browser for the comprehensive overview and navigation to all analysis components.

### 📊 Static Analysis
Navigate to `static_plots/` for publication-ready charts and visualizations suitable for reports and presentations.

### 🎮 Interactive Exploration  
Explore `interactive_plots/` for detailed interactive analysis with zoom, filter, and drill-down capabilities.

### 📋 Executive Summary
Review `executive_summary.json` for key insights, recommendations, and high-level analysis results.

### 🔬 Pipeline Profiles
Individual pipeline detailed profiles are available in `pipeline_profiles/` with comprehensive operational analysis.

## Data Quality & Coverage

- **Analysis Period:** {(pd.to_datetime(data_summary.get('date_range', {}).get('end', '2025-01-01')) - pd.to_datetime(data_summary.get('date_range', {}).get('start', '2022-01-01'))).days} days
- **Records Analyzed:** {data_summary.get('total_records', 0):,}
- **Pipeline Coverage:** {executive_summary['analysis_metadata']['pipelines_analyzed']} of {executive_summary['analysis_metadata']['total_pipelines_in_system']} total pipelines
- **Entity Resolution:** Applied canonical pipeline names for consistency

## Technical Specifications

- **Programming Language:** Python 3.11+
- **Key Libraries:** pandas, numpy, matplotlib, seaborn, plotly, statsmodels
- **Statistical Methods:** Time series analysis, seasonal decomposition, change point detection
- **Visualization:** Static (matplotlib/seaborn) and interactive (plotly) charts
- **Configuration:** YAML-based analysis parameters in `config/trend_analysis.yml`

## Recommendations

{chr(10).join(f"- {rec}" for rec in executive_summary.get('recommendations', []))}

## Support & Documentation

For questions about the analysis methodology, data sources, or result interpretation:

1. Review the configuration file: `config/trend_analysis.yml`
2. Examine the source code: `src/trend_analysis/`
3. Check the executive summary: `executive_summary.json`
4. Explore the interactive dashboard: `dashboard_summary.html`

---

*Analysis generated by the Natural Gas Pipeline Trend Analysis System*  
*Repository: Synmax Interview Project*  
*Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}*
"""
    
    return readme_content


if __name__ == "__main__":
    exit_code = main()
    sys.exit(exit_code)
