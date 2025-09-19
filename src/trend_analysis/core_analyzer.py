#!/usr/bin/env python3
"""
Core Trend Analyzer
Main engine for comprehensive natural gas pipeline trend analysis

Provides system-wide and pipeline-specific trend analysis including:
- Top N pipeline identification and ranking
- Multi-granularity temporal aggregation (daily, weekly, monthly, quarterly, yearly)
- Comprehensive netflow analysis (absolute, utilization, directional)
- Statistical trend detection and decomposition
- Change point detection and growth analysis
"""

import pandas as pd
import numpy as np
import yaml
from pathlib import Path
from typing import Dict, List, Tuple, Optional, Union
import warnings
warnings.filterwarnings('ignore')
from utils.paths import get_repo_root, results_dir, get_canonical_data_file
from .trend_metrics import TrendMetrics


class TrendAnalyzer:
    """Main trend analysis engine for natural gas pipeline data."""
    
    def __init__(self, config_path: str = None):
        """Initialize with configuration."""
        self.repo_root = get_repo_root()
        
        # Load configuration
        if config_path is None:
            config_path = self.repo_root / "config" / "trend_analysis.yml"
        
        with open(config_path, 'r') as f:
            self.config = yaml.safe_load(f)
        
        # Initialize components
        self.trend_metrics = TrendMetrics(self.config)
        self.data_file = get_canonical_data_file()
        self.output_dir = results_dir() / "trend_analysis"
        self.output_dir.mkdir(parents=True, exist_ok=True)
        
        # Data containers
        self.raw_data = None
        self.processed_data = None
        self.top_pipelines = None
        self.system_wide_results = {}
        self.pipeline_results = {}
        
    def load_and_prepare_data(self) -> pd.DataFrame:
        """Load and prepare the canonical dataset."""
        print("📁 Loading canonical dataset...")
        
        # Load data
        df = pd.read_parquet(DATA_FILE)
        print(f"   Loaded {len(df):,} records")
        
        # Use canonical pipeline names if configured
        pipeline_col = 'er_pipeline_name_canonical' if self.config['analysis_scope']['use_canonical_names'] else 'pipeline_name'
        
        # Prepare essential columns
        df = df.copy()
        df['eff_gas_day'] = pd.to_datetime(df['eff_gas_day'])
        
        # Calculate netflow (signed quantity)
        df['netflow'] = df['scheduled_quantity'] * df['rec_del_sign']
        df['absolute_flow'] = df['scheduled_quantity'].abs()
        
        # Filter date range if specified
        date_config = self.config['analysis_scope']['date_range']
        if date_config['start']:
            start_date = pd.to_datetime(date_config['start'])
            df = df[df['eff_gas_day'] >= start_date]
        if date_config['end']:
            end_date = pd.to_datetime(date_config['end'])
            df = df[df['eff_gas_day'] <= end_date]
        
        # Clean data
        df = df.dropna(subset=['eff_gas_day', 'scheduled_quantity', pipeline_col])
        df = df[df[pipeline_col].notna()]
        
        # Rename pipeline column for consistency
        df['pipeline_name_analysis'] = df[pipeline_col]
        
        print(f"   After cleaning: {len(df):,} records")
        print(f"   Date range: {df['eff_gas_day'].min()} to {df['eff_gas_day'].max()}")
        print(f"   Unique pipelines: {df['pipeline_name_analysis'].nunique()}")
        
        self.raw_data = df
        return df
    
    def identify_top_pipelines(self) -> List[str]:
        """Identify top N pipelines by ranking criteria."""
        if self.raw_data is None:
            raise ValueError("Data not loaded. Call load_and_prepare_data() first.")
        
        ranking_metric = self.config['pipeline_selection']['ranking_metric']
        top_n = self.config['pipeline_selection']['top_n']
        min_days_active = self.config['pipeline_selection']['min_days_active']
        
        print(f"🔍 Identifying top {top_n} pipelines by {ranking_metric}...")
        
        # Calculate pipeline statistics
        pipeline_stats = self.raw_data.groupby('pipeline_name_analysis').agg({
            'netflow': ['sum', 'mean', 'std', 'count'],
            'absolute_flow': ['sum', 'mean'],
            'eff_gas_day': 'nunique'
        }).round(2)
        
        # Flatten column names
        pipeline_stats.columns = [
            'netflow_total', 'netflow_mean', 'netflow_std', 'transaction_count',
            'absolute_flow_total', 'absolute_flow_mean', 'active_days'
        ]
        
        # Filter by minimum activity
        pipeline_stats = pipeline_stats[pipeline_stats['active_days'] >= min_days_active]
        
        # Rank pipelines
        if ranking_metric == 'total_volume':
            ranking_column = 'absolute_flow_total'
        elif ranking_metric == 'netflow_total':
            ranking_column = 'netflow_total'
        elif ranking_metric == 'transaction_count':
            ranking_column = 'transaction_count'
        else:
            ranking_column = 'absolute_flow_total'  # default
        
        # Get top pipelines
        top_pipelines = pipeline_stats.nlargest(top_n, ranking_column).index.tolist()
        
        print(f"   Selected {len(top_pipelines)} pipelines:")
        for i, pipeline in enumerate(top_pipelines[:10], 1):  # Show top 10
            stats = pipeline_stats.loc[pipeline]
            print(f"   {i:2d}. {pipeline[:50]:<50} | Vol: {stats['absolute_flow_total']:>12,.0f} | Days: {stats['active_days']:>4.0f}")
        
        if len(top_pipelines) > 10:
            print(f"   ... and {len(top_pipelines) - 10} more pipelines")
        
        # Save pipeline rankings
        pipeline_stats_reset = pipeline_stats.reset_index()
        pipeline_stats_reset.to_csv(self.output_dir / "pipeline_rankings.csv", index=False)
        
        self.top_pipelines = top_pipelines
        return top_pipelines
    
    def create_temporal_aggregations(self, df: pd.DataFrame = None) -> Dict[str, pd.DataFrame]:
        """Create aggregations at different temporal granularities."""
        if df is None:
            df = self.raw_data
        
        aggregations = {}
        time_config = self.config['time_granularity']
        
        print("📅 Creating temporal aggregations...")
        
        # Daily aggregation
        if time_config['daily']['enabled']:
            daily = df.groupby(['pipeline_name_analysis', 'eff_gas_day']).agg({
                'netflow': time_config['daily']['aggregation_method'],
                'absolute_flow': 'sum',
                'scheduled_quantity': 'count'
            }).reset_index()
            daily.columns = ['pipeline_name', 'date', 'netflow', 'absolute_flow', 'transaction_count']
            aggregations['daily'] = daily
            print(f"   Daily: {len(daily)} records")
        
        # Weekly aggregation
        if time_config['weekly']['enabled']:
            df_weekly = df.copy()
            df_weekly['week_start'] = df_weekly['eff_gas_day'].dt.to_period('W').dt.start_time
            weekly = df_weekly.groupby(['pipeline_name_analysis', 'week_start']).agg({
                'netflow': time_config['weekly']['aggregation_method'],
                'absolute_flow': 'sum',
                'scheduled_quantity': 'count'
            }).reset_index()
            weekly.columns = ['pipeline_name', 'date', 'netflow', 'absolute_flow', 'transaction_count']
            aggregations['weekly'] = weekly
            print(f"   Weekly: {len(weekly)} records")
        
        # Monthly aggregation
        if time_config['monthly']['enabled']:
            df_monthly = df.copy()
            df_monthly['month_start'] = df_monthly['eff_gas_day'].dt.to_period('M').dt.start_time
            monthly = df_monthly.groupby(['pipeline_name_analysis', 'month_start']).agg({
                'netflow': time_config['monthly']['aggregation_method'],
                'absolute_flow': 'sum',
                'scheduled_quantity': 'count'
            }).reset_index()
            monthly.columns = ['pipeline_name', 'date', 'netflow', 'absolute_flow', 'transaction_count']
            aggregations['monthly'] = monthly
            print(f"   Monthly: {len(monthly)} records")
        
        # Quarterly aggregation
        if time_config['quarterly']['enabled']:
            df_quarterly = df.copy()
            df_quarterly['quarter_start'] = df_quarterly['eff_gas_day'].dt.to_period('Q').dt.start_time
            quarterly = df_quarterly.groupby(['pipeline_name_analysis', 'quarter_start']).agg({
                'netflow': time_config['quarterly']['aggregation_method'],
                'absolute_flow': 'sum',
                'scheduled_quantity': 'count'
            }).reset_index()
            quarterly.columns = ['pipeline_name', 'date', 'netflow', 'absolute_flow', 'transaction_count']
            aggregations['quarterly'] = quarterly
            print(f"   Quarterly: {len(quarterly)} records")
        
        # Yearly aggregation
        if time_config['yearly']['enabled']:
            df_yearly = df.copy()
            df_yearly['year_start'] = df_yearly['eff_gas_day'].dt.to_period('Y').dt.start_time
            yearly = df_yearly.groupby(['pipeline_name_analysis', 'year_start']).agg({
                'netflow': time_config['yearly']['aggregation_method'],
                'absolute_flow': 'sum',
                'scheduled_quantity': 'count'
            }).reset_index()
            yearly.columns = ['pipeline_name', 'date', 'netflow', 'absolute_flow', 'transaction_count']
            aggregations['yearly'] = yearly
            print(f"   Yearly: {len(yearly)} records")
        
        return aggregations
    
    def analyze_system_wide_trends(self, aggregations: Dict[str, pd.DataFrame]) -> Dict:
        """Analyze system-wide trends across all pipelines."""
        print("🌐 Analyzing system-wide trends...")
        
        system_results = {}
        
        for granularity, data in aggregations.items():
            print(f"   Processing {granularity} data...")
            
            # System-wide aggregation
            system_data = data.groupby('date').agg({
                'netflow': 'sum',
                'absolute_flow': 'sum',
                'transaction_count': 'sum'
            }).reset_index()
            
            granularity_results = {}
            
            # Analyze netflow trends
            netflow_series = system_data.set_index('date')['netflow']
            
            # Moving averages
            if self.config['statistical_methods']['moving_averages']['enabled']:
                ma_results = self.trend_metrics.calculate_moving_averages(netflow_series)
                granularity_results['moving_averages'] = ma_results
            
            # Seasonal decomposition
            if self.config['statistical_methods']['decomposition']['enabled'] and len(netflow_series) > 730:  # Need enough data
                decomp_results = self.trend_metrics.seasonal_decomposition(netflow_series)
                granularity_results['seasonal_decomposition'] = decomp_results
            
            # Volatility analysis
            if self.config['trend_analysis']['volatility_analysis']['enabled']:
                volatility_results = self.trend_metrics.calculate_volatility_metrics(netflow_series)
                granularity_results['volatility'] = volatility_results
            
            # Growth analysis
            if self.config['trend_analysis']['growth_analysis']['enabled']:
                growth_results = self.trend_metrics.calculate_growth_metrics(netflow_series)
                granularity_results['growth'] = growth_results
            
            # Trend strength
            trend_strength = self.trend_metrics.detect_trend_strength(netflow_series)
            granularity_results['trend_strength'] = trend_strength
            
            # Change point detection
            if self.config['trend_analysis']['change_point_detection']['enabled']:
                change_points = self.trend_metrics.detect_change_points(netflow_series)
                granularity_results['change_points'] = change_points
            
            # Summary statistics
            trend_summary = self.trend_metrics.calculate_trend_summary(netflow_series)
            granularity_results['summary'] = trend_summary
            
            # Store raw data
            granularity_results['raw_data'] = system_data
            
            system_results[granularity] = granularity_results
        
        self.system_wide_results = system_results
        return system_results
    
    def analyze_individual_pipelines(self, aggregations: Dict[str, pd.DataFrame]) -> Dict:
        """Analyze trends for individual top pipelines."""
        if self.top_pipelines is None:
            raise ValueError("Top pipelines not identified. Call identify_top_pipelines() first.")
        
        print(f"🏭 Analyzing individual pipeline trends for top {len(self.top_pipelines)} pipelines...")
        
        pipeline_results = {}
        
        for i, pipeline in enumerate(self.top_pipelines, 1):
            print(f"   Processing {i:2d}/{len(self.top_pipelines)}: {pipeline[:50]}...")
            
            pipeline_analysis = {}
            
            for granularity, data in aggregations.items():
                # Filter data for this pipeline
                pipeline_data = data[data['pipeline_name'] == pipeline].copy()
                
                if len(pipeline_data) == 0:
                    continue
                
                granularity_results = {}
                
                # Sort by date and set index
                pipeline_data = pipeline_data.sort_values('date').set_index('date')
                netflow_series = pipeline_data['netflow']
                
                # Skip if insufficient data
                if len(netflow_series.dropna()) < 10:
                    continue
                
                # Moving averages
                if self.config['statistical_methods']['moving_averages']['enabled']:
                    ma_results = self.trend_metrics.calculate_moving_averages(netflow_series)
                    granularity_results['moving_averages'] = ma_results
                
                # Seasonal decomposition (only for daily/weekly with enough data)
                if (self.config['statistical_methods']['decomposition']['enabled'] and 
                    granularity in ['daily', 'weekly'] and len(netflow_series) > 365):
                    decomp_results = self.trend_metrics.seasonal_decomposition(
                        netflow_series, 
                        period=365 if granularity == 'daily' else 52
                    )
                    granularity_results['seasonal_decomposition'] = decomp_results
                
                # Volatility analysis
                if self.config['trend_analysis']['volatility_analysis']['enabled']:
                    volatility_results = self.trend_metrics.calculate_volatility_metrics(netflow_series)
                    granularity_results['volatility'] = volatility_results
                
                # Growth analysis
                if self.config['trend_analysis']['growth_analysis']['enabled']:
                    growth_results = self.trend_metrics.calculate_growth_metrics(netflow_series)
                    granularity_results['growth'] = growth_results
                
                # Trend strength
                trend_strength = self.trend_metrics.detect_trend_strength(netflow_series)
                granularity_results['trend_strength'] = trend_strength
                
                # Change point detection
                if (self.config['trend_analysis']['change_point_detection']['enabled'] and 
                    len(netflow_series.dropna()) > 60):
                    change_points = self.trend_metrics.detect_change_points(netflow_series)
                    granularity_results['change_points'] = change_points
                
                # Summary statistics
                trend_summary = self.trend_metrics.calculate_trend_summary(netflow_series)
                granularity_results['summary'] = trend_summary
                
                # Store raw data
                granularity_results['raw_data'] = pipeline_data
                
                pipeline_analysis[granularity] = granularity_results
            
            pipeline_results[pipeline] = pipeline_analysis
        
        self.pipeline_results = pipeline_results
        return pipeline_results
    
    def analyze_directional_patterns(self, df: pd.DataFrame = None) -> Dict:
        """Analyze receipt vs delivery patterns."""
        if df is None:
            df = self.raw_data
        
        print("🔄 Analyzing directional flow patterns...")
        
        # Separate receipts and deliveries
        receipts = df[df['rec_del_sign'] == 1].copy()
        deliveries = df[df['rec_del_sign'] == -1].copy()
        
        directional_results = {}
        
        # System-wide directional analysis
        system_receipts = receipts.groupby('eff_gas_day')['scheduled_quantity'].sum()
        system_deliveries = deliveries.groupby('eff_gas_day')['scheduled_quantity'].sum()
        
        directional_results['system_wide'] = {
            'receipts': system_receipts,
            'deliveries': system_deliveries,
            'net_balance': system_receipts - system_deliveries,
            'total_throughput': system_receipts + system_deliveries
        }
        
        # Pipeline-level directional analysis
        pipeline_directional = {}
        
        for pipeline in self.top_pipelines:
            pipeline_receipts = receipts[receipts['pipeline_name_analysis'] == pipeline].groupby('eff_gas_day')['scheduled_quantity'].sum()
            pipeline_deliveries = deliveries[deliveries['pipeline_name_analysis'] == pipeline].groupby('eff_gas_day')['scheduled_quantity'].sum()
            
            pipeline_directional[pipeline] = {
                'receipts': pipeline_receipts,
                'deliveries': pipeline_deliveries,
                'net_balance': pipeline_receipts - pipeline_deliveries,
                'total_throughput': pipeline_receipts + pipeline_deliveries
            }
        
        directional_results['pipelines'] = pipeline_directional
        
        return directional_results
    
    def run_comprehensive_analysis(self) -> Dict:
        """Run the complete trend analysis pipeline."""
        print("🚀 Starting comprehensive trend analysis...")
        print("=" * 60)
        
        # 1. Load and prepare data
        self.load_and_prepare_data()
        
        # 2. Identify top pipelines
        self.identify_top_pipelines()
        
        # 3. Create temporal aggregations
        aggregations = self.create_temporal_aggregations()
        
        # 4. System-wide analysis
        system_results = self.analyze_system_wide_trends(aggregations)
        
        # 5. Individual pipeline analysis
        pipeline_results = self.analyze_individual_pipelines(aggregations)
        
        # 6. Directional analysis
        directional_results = self.analyze_directional_patterns()
        
        # 7. Compile comprehensive results
        comprehensive_results = {
            'metadata': {
                'analysis_timestamp': pd.Timestamp.now().isoformat(),
                'config': self.config,
                'data_summary': {
                    'total_records': len(self.raw_data),
                    'date_range': {
                        'start': self.raw_data['eff_gas_day'].min().isoformat(),
                        'end': self.raw_data['eff_gas_day'].max().isoformat()
                    },
                    'top_pipelines': self.top_pipelines,
                    'total_pipelines': self.raw_data['pipeline_name_analysis'].nunique()
                }
            },
            'system_wide': system_results,
            'individual_pipelines': pipeline_results,
            'directional_analysis': directional_results,
            'temporal_aggregations': aggregations
        }
        
        print("=" * 60)
        print("✅ Comprehensive trend analysis completed!")
        print(f"   System-wide trends: {len(system_results)} granularities")
        print(f"   Individual pipelines: {len(pipeline_results)} pipelines")
        print(f"   Directional analysis: receipts vs deliveries")
        print(f"   Results stored in: {self.output_dir}")
        
        return comprehensive_results
    
    def save_results(self, results: Dict, formats: List[str] = None) -> None:
        """Save analysis results in multiple formats."""
        if formats is None:
            formats = self.config['output']['formats']
        
        print("💾 Saving analysis results...")
        
        # Create output directories
        output_dirs = {
            'system_wide': self.output_dir / 'system_wide',
            'individual': self.output_dir / 'individual_pipelines', 
            'comparative': self.output_dir / 'comparative',
            'reports': self.output_dir / 'reports'
        }
        
        for dir_path in output_dirs.values():
            dir_path.mkdir(parents=True, exist_ok=True)
        
        # Save system-wide results
        self._save_system_wide_results(results['system_wide'], output_dirs['system_wide'], formats)
        
        # Save individual pipeline results
        self._save_individual_results(results['individual_pipelines'], output_dirs['individual'], formats)
        
        # Save comparative analysis
        self._save_comparative_analysis(results, output_dirs['comparative'], formats)
        
        print(f"   Results saved to: {self.output_dir}")
    
    def _save_system_wide_results(self, system_results: Dict, output_dir: Path, formats: List[str]) -> None:
        """Save system-wide trend analysis results."""
        for granularity, data in system_results.items():
            granularity_dir = output_dir / granularity
            granularity_dir.mkdir(parents=True, exist_ok=True)
            
            # Save raw data
            if 'raw_data' in data:
                raw_data = data['raw_data']
                if 'csv' in formats:
                    raw_data.to_csv(granularity_dir / f"system_wide_{granularity}_data.csv", index=False)
                if 'xlsx' in formats:
                    raw_data.to_excel(granularity_dir / f"system_wide_{granularity}_data.xlsx", index=False)
                if 'parquet' in formats:
                    raw_data.to_parquet(granularity_dir / f"system_wide_{granularity}_data.parquet", index=False)
            
            # Save moving averages
            if 'moving_averages' in data and 'csv' in formats:
                data['moving_averages'].to_csv(granularity_dir / f"system_wide_{granularity}_moving_averages.csv")
            
            # Save volatility metrics
            if 'volatility' in data and 'csv' in formats:
                data['volatility'].to_csv(granularity_dir / f"system_wide_{granularity}_volatility.csv")
            
            # Save growth metrics
            if 'growth' in data and 'csv' in formats:
                data['growth'].to_csv(granularity_dir / f"system_wide_{granularity}_growth.csv")
    
    def _save_individual_results(self, pipeline_results: Dict, output_dir: Path, formats: List[str]) -> None:
        """Save individual pipeline analysis results."""
        for pipeline, pipeline_data in pipeline_results.items():
            # Sanitize pipeline name for file system
            safe_name = "".join(c for c in pipeline if c.isalnum() or c in (' ', '-', '_')).rstrip()[:50]
            pipeline_dir = output_dir / safe_name
            pipeline_dir.mkdir(parents=True, exist_ok=True)
            
            for granularity, data in pipeline_data.items():
                # Save raw data
                if 'raw_data' in data:
                    raw_data = data['raw_data']
                    if 'csv' in formats:
                        raw_data.to_csv(pipeline_dir / f"{granularity}_data.csv")
                    if 'xlsx' in formats:
                        raw_data.to_excel(pipeline_dir / f"{granularity}_data.xlsx")
    
    def _save_comparative_analysis(self, results: Dict, output_dir: Path, formats: List[str]) -> None:
        """Save comparative analysis across pipelines."""
        # Create pipeline comparison summaries
        comparison_data = []
        
        for pipeline, pipeline_data in results['individual_pipelines'].items():
            for granularity, data in pipeline_data.items():
                if 'summary' in data:
                    summary = data['summary']
                    if 'basic_stats' in summary:
                        stats = summary['basic_stats']
                        comparison_data.append({
                            'pipeline': pipeline,
                            'granularity': granularity,
                            'mean_netflow': stats.get('mean', 0),
                            'std_netflow': stats.get('std', 0),
                            'min_netflow': stats.get('min', 0),
                            'max_netflow': stats.get('max', 0),
                            'data_points': stats.get('count', 0)
                        })
        
        if comparison_data:
            comparison_df = pd.DataFrame(comparison_data)
            if 'csv' in formats:
                comparison_df.to_csv(output_dir / "pipeline_comparison_summary.csv", index=False)
            if 'xlsx' in formats:
                comparison_df.to_excel(output_dir / "pipeline_comparison_summary.xlsx", index=False)
