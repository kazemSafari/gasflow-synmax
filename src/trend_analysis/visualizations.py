#!/usr/bin/env python3
"""
Trend Visualizations Module
Comprehensive visualization suite for natural gas pipeline trend analysis

Provides static and interactive visualizations including:
- Time series plots with trend lines
- Seasonal decomposition visualizations
- Moving average overlays
- Volatility and growth charts
- Comparative pipeline analysis
- Interactive dashboards and drill-down capabilities
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import seaborn as sns
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots
import plotly.offline as pyo
from pathlib import Path
from typing import Dict, List, Tuple, Optional, Union
import warnings
warnings.filterwarnings('ignore')


class TrendVisualizer:
    """Comprehensive visualization suite for trend analysis."""
    
    def __init__(self, config: Dict, output_dir: Path):
        """Initialize with configuration and output directory."""
        self.config = config
        self.output_dir = output_dir
        self.viz_config = config.get('visualization', {})
        
        # Configure matplotlib
        plt.style.use(self.viz_config.get('style', 'seaborn-v0_8-whitegrid'))
        sns.set_palette(self.viz_config.get('color_palette', 'husl'))
        
        # Set figure defaults
        fig_size = self.viz_config.get('figure_size', [14, 8])
        dpi = self.viz_config.get('dpi', 300)
        plt.rcParams['figure.figsize'] = fig_size
        plt.rcParams['figure.dpi'] = dpi
        plt.rcParams['savefig.dpi'] = dpi
        plt.rcParams['font.size'] = 10
        plt.rcParams['axes.grid'] = True
        plt.ioff()
        
        # Plotly configuration
        self.plotly_theme = self.viz_config.get('interactive', {}).get('theme', 'plotly_white')
        
        # Create visualization directories
        self.static_dir = output_dir / 'static_plots'
        self.interactive_dir = output_dir / 'interactive_plots'
        self.static_dir.mkdir(parents=True, exist_ok=True)
        self.interactive_dir.mkdir(parents=True, exist_ok=True)
    
    def create_system_wide_visualizations(self, system_results: Dict) -> Dict[str, List[str]]:
        """Create comprehensive system-wide visualizations."""
        print("📊 Creating system-wide visualizations...")
        
        created_files = {
            'static': [],
            'interactive': []
        }
        
        for granularity, data in system_results.items():
            if 'raw_data' not in data:
                continue
            
            print(f"   Processing {granularity} system-wide plots...")
            
            raw_data = data['raw_data']
            netflow_series = raw_data.set_index('date')['netflow']
            
            # Static visualizations
            if self.viz_config.get('static_plots', True):
                static_files = self._create_static_system_plots(granularity, raw_data, data)
                created_files['static'].extend(static_files)
            
            # Interactive visualizations
            if self.viz_config.get('interactive_plots', True):
                interactive_files = self._create_interactive_system_plots(granularity, raw_data, data)
                created_files['interactive'].extend(interactive_files)
        
        return created_files
    
    def create_individual_pipeline_visualizations(self, pipeline_results: Dict) -> Dict[str, List[str]]:
        """Create visualizations for individual pipelines."""
        print("🏭 Creating individual pipeline visualizations...")
        
        created_files = {
            'static': [],
            'interactive': []
        }
        
        for i, (pipeline, pipeline_data) in enumerate(pipeline_results.items(), 1):
            # Sanitize pipeline name for filenames
            safe_name = "".join(c for c in pipeline if c.isalnum() or c in (' ', '-', '_')).strip()[:50]
            print(f"   Processing {i:2d}/{len(pipeline_results)}: {safe_name}...")
            
            # Create pipeline-specific directory
            pipeline_static_dir = self.static_dir / 'individual_pipelines' / safe_name
            pipeline_interactive_dir = self.interactive_dir / 'individual_pipelines' / safe_name
            pipeline_static_dir.mkdir(parents=True, exist_ok=True)
            pipeline_interactive_dir.mkdir(parents=True, exist_ok=True)
            
            # Process each granularity
            for granularity, granularity_data in pipeline_data.items():
                if 'raw_data' not in granularity_data:
                    continue
                
                raw_data = granularity_data['raw_data']
                
                # Static visualizations
                if self.viz_config.get('static_plots', True):
                    static_files = self._create_static_pipeline_plots(
                        pipeline, safe_name, granularity, raw_data, 
                        granularity_data, pipeline_static_dir
                    )
                    created_files['static'].extend(static_files)
                
                # Interactive visualizations
                if self.viz_config.get('interactive_plots', True):
                    interactive_files = self._create_interactive_pipeline_plots(
                        pipeline, safe_name, granularity, raw_data, 
                        granularity_data, pipeline_interactive_dir
                    )
                    created_files['interactive'].extend(interactive_files)
        
        return created_files
    
    def create_comparative_visualizations(self, results: Dict) -> Dict[str, List[str]]:
        """Create comparative visualizations across pipelines."""
        print("📈 Creating comparative visualizations...")
        
        created_files = {
            'static': [],
            'interactive': []
        }
        
        comparative_static_dir = self.static_dir / 'comparative'
        comparative_interactive_dir = self.interactive_dir / 'comparative'
        comparative_static_dir.mkdir(parents=True, exist_ok=True)
        comparative_interactive_dir.mkdir(parents=True, exist_ok=True)
        
        # Pipeline comparison plots
        pipeline_results = results.get('individual_pipelines', {})
        
        if len(pipeline_results) > 1:
            # Static comparative plots
            if self.viz_config.get('static_plots', True):
                static_files = self._create_static_comparative_plots(
                    pipeline_results, comparative_static_dir
                )
                created_files['static'].extend(static_files)
            
            # Interactive comparative plots
            if self.viz_config.get('interactive_plots', True):
                interactive_files = self._create_interactive_comparative_plots(
                    pipeline_results, comparative_interactive_dir
                )
                created_files['interactive'].extend(interactive_files)
        
        return created_files
    
    def _create_static_system_plots(self, granularity: str, raw_data: pd.DataFrame, 
                                  analysis_data: Dict) -> List[str]:
        """Create static plots for system-wide analysis."""
        created_files = []
        
        # 1. Time series with trend line
        fig, ax = plt.subplots(1, 1, figsize=(16, 8))
        dates = raw_data['date']
        netflow = raw_data['netflow']
        
        ax.plot(dates, netflow / 1e6, linewidth=1.5, alpha=0.8, color='steelblue', label='Net Flow')
        
        # Add trend line if available
        if 'trend_strength' in analysis_data:
            trend_data = analysis_data['trend_strength']
            if 'linear_trend' in trend_data:
                slope = trend_data['linear_trend']['slope']
                intercept = trend_data['linear_trend']['r_squared']
                x_trend = np.arange(len(netflow))
                y_trend = (slope * x_trend + np.mean(netflow.values)) / 1e6
                ax.plot(dates, y_trend, '--', color='red', alpha=0.7, linewidth=2, label=f'Trend (R²={intercept:.3f})')
        
        ax.set_title(f'System-Wide Net Flow Trends - {granularity.title()}\nNatural Gas Pipeline Network', 
                    fontsize=14, fontweight='bold')
        ax.set_xlabel('Date', fontsize=12)
        ax.set_ylabel('Net Flow (Millions)', fontsize=12)
        ax.legend()
        ax.grid(True, alpha=0.3)
        
        # Format x-axis dates
        if granularity == 'daily':
            ax.xaxis.set_major_formatter(mdates.DateFormatter('%Y-%m'))
            ax.xaxis.set_major_locator(mdates.MonthLocator(interval=3))
        plt.setp(ax.xaxis.get_majorticklabels(), rotation=45)
        
        plt.tight_layout()
        filename = f'system_wide_{granularity}_netflow_trend.png'
        filepath = self.static_dir / filename
        plt.savefig(filepath, bbox_inches='tight')
        plt.close()
        created_files.append(str(filepath))
        
        # 2. Moving averages plot
        if 'moving_averages' in analysis_data:
            ma_data = analysis_data['moving_averages']
            
            fig, ax = plt.subplots(1, 1, figsize=(16, 8))
            
            ax.plot(ma_data.index, ma_data['original'] / 1e6, linewidth=1, alpha=0.6, 
                   color='lightgray', label='Original')
            
            # Plot different moving averages
            colors = ['blue', 'red', 'green', 'purple', 'orange']
            ma_columns = [col for col in ma_data.columns if col.startswith('sma_')][:5]
            
            for i, col in enumerate(ma_columns):
                window = col.split('_')[1]
                ax.plot(ma_data.index, ma_data[col] / 1e6, 
                       linewidth=2, color=colors[i], 
                       label=f'{window}-Period MA')
            
            ax.set_title(f'System-Wide Moving Averages - {granularity.title()}\nNatural Gas Pipeline Network', 
                        fontsize=14, fontweight='bold')
            ax.set_xlabel('Date', fontsize=12)
            ax.set_ylabel('Net Flow (Millions)', fontsize=12)
            ax.legend()
            ax.grid(True, alpha=0.3)
            plt.setp(ax.xaxis.get_majorticklabels(), rotation=45)
            
            plt.tight_layout()
            filename = f'system_wide_{granularity}_moving_averages.png'
            filepath = self.static_dir / filename
            plt.savefig(filepath, bbox_inches='tight')
            plt.close()
            created_files.append(str(filepath))
        
        # 3. Volatility analysis
        if 'volatility' in analysis_data:
            volatility_data = analysis_data['volatility']
            
            fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(16, 10))
            
            # Rolling standard deviation
            rolling_std_cols = [col for col in volatility_data.columns if col.startswith('rolling_std_')]
            for col in rolling_std_cols[:3]:  # Show top 3
                window = col.split('_')[2]
                ax1.plot(volatility_data.index, volatility_data[col] / 1e6, 
                        label=f'{window}-Day Rolling StdDev')
            
            ax1.set_title('System-Wide Flow Volatility', fontsize=12, fontweight='bold')
            ax1.set_ylabel('Standard Deviation (Millions)', fontsize=10)
            ax1.legend()
            ax1.grid(True, alpha=0.3)
            
            # Coefficient of variation
            cv_cols = [col for col in volatility_data.columns if col.startswith('coeff_var_')]
            for col in cv_cols[:3]:  # Show top 3
                window = col.split('_')[2]
                ax2.plot(volatility_data.index, volatility_data[col], 
                        label=f'{window}-Day Coeff. of Variation')
            
            ax2.set_title('System-Wide Flow Coefficient of Variation', fontsize=12, fontweight='bold')
            ax2.set_xlabel('Date', fontsize=10)
            ax2.set_ylabel('Coefficient of Variation', fontsize=10)
            ax2.legend()
            ax2.grid(True, alpha=0.3)
            
            plt.setp(ax2.xaxis.get_majorticklabels(), rotation=45)
            plt.tight_layout()
            filename = f'system_wide_{granularity}_volatility.png'
            filepath = self.static_dir / filename
            plt.savefig(filepath, bbox_inches='tight')
            plt.close()
            created_files.append(str(filepath))
        
        # 4. Seasonal decomposition
        if 'seasonal_decomposition' in analysis_data:
            seasonal_results = analysis_data['seasonal_decomposition']
            if 'classical' in seasonal_results:
                classical = seasonal_results['classical']
                
                fig, axes = plt.subplots(4, 1, figsize=(16, 12))
                
                # Original series
                axes[0].plot(classical['observed'].index, classical['observed'] / 1e6)
                axes[0].set_title('Observed', fontsize=10)
                axes[0].set_ylabel('Net Flow (Millions)', fontsize=9)
                
                # Trend
                axes[1].plot(classical['trend'].index, classical['trend'] / 1e6, color='red')
                axes[1].set_title('Trend', fontsize=10)
                axes[1].set_ylabel('Trend (Millions)', fontsize=9)
                
                # Seasonal
                axes[2].plot(classical['seasonal'].index, classical['seasonal'] / 1e6, color='green')
                axes[2].set_title('Seasonal', fontsize=10)
                axes[2].set_ylabel('Seasonal (Millions)', fontsize=9)
                
                # Residual
                axes[3].plot(classical['residual'].index, classical['residual'] / 1e6, color='orange')
                axes[3].set_title('Residual', fontsize=10)
                axes[3].set_ylabel('Residual (Millions)', fontsize=9)
                axes[3].set_xlabel('Date', fontsize=10)
                
                for ax in axes:
                    ax.grid(True, alpha=0.3)
                    plt.setp(ax.xaxis.get_majorticklabels(), rotation=45, fontsize=8)
                
                plt.suptitle(f'System-Wide Seasonal Decomposition - {granularity.title()}', 
                           fontsize=14, fontweight='bold')
                plt.tight_layout()
                filename = f'system_wide_{granularity}_seasonal_decomposition.png'
                filepath = self.static_dir / filename
                plt.savefig(filepath, bbox_inches='tight')
                plt.close()
                created_files.append(str(filepath))
        
        return created_files
    
    def _create_interactive_system_plots(self, granularity: str, raw_data: pd.DataFrame, 
                                       analysis_data: Dict) -> List[str]:
        """Create interactive plots for system-wide analysis."""
        created_files = []
        
        # 1. Interactive time series with trend analysis
        fig = go.Figure()
        
        dates = raw_data['date']
        netflow = raw_data['netflow'] / 1e6
        
        # Main time series
        fig.add_trace(go.Scatter(
            x=dates, y=netflow,
            mode='lines',
            name='Net Flow',
            line=dict(color='steelblue', width=2),
            hovertemplate='<b>Date:</b> %{x}<br><b>Net Flow:</b> %{y:.1f}M<extra></extra>'
        ))
        
        # Add moving averages if available
        if 'moving_averages' in analysis_data:
            ma_data = analysis_data['moving_averages']
            colors = ['red', 'green', 'purple', 'orange', 'brown']
            ma_columns = [col for col in ma_data.columns if col.startswith('sma_')][:5]
            
            for i, col in enumerate(ma_columns):
                window = col.split('_')[1]
                fig.add_trace(go.Scatter(
                    x=ma_data.index, y=ma_data[col] / 1e6,
                    mode='lines',
                    name=f'{window}-Day MA',
                    line=dict(color=colors[i], width=2, dash='dash'),
                    hovertemplate=f'<b>Date:</b> %{{x}}<br><b>{window}-Day MA:</b> %{{y:.1f}}M<extra></extra>'
                ))
        
        fig.update_layout(
            title=f'System-Wide Net Flow Trends - {granularity.title()}<br>Natural Gas Pipeline Network',
            xaxis_title='Date',
            yaxis_title='Net Flow (Millions)',
            template=self.plotly_theme,
            hovermode='x unified',
            showlegend=True,
            width=1200,
            height=600
        )
        
        filename = f'system_wide_{granularity}_interactive_trends.html'
        filepath = self.interactive_dir / filename
        pyo.plot(fig, filename=str(filepath), auto_open=False)
        created_files.append(str(filepath))
        
        # 2. Interactive volatility dashboard
        if 'volatility' in analysis_data:
            volatility_data = analysis_data['volatility']
            
            fig = make_subplots(
                rows=2, cols=1,
                subplot_titles=('Rolling Standard Deviation', 'Coefficient of Variation'),
                vertical_spacing=0.1
            )
            
            # Rolling standard deviation
            rolling_std_cols = [col for col in volatility_data.columns if col.startswith('rolling_std_')][:3]
            colors = ['blue', 'red', 'green']
            
            for i, col in enumerate(rolling_std_cols):
                window = col.split('_')[2]
                fig.add_trace(go.Scatter(
                    x=volatility_data.index, y=volatility_data[col] / 1e6,
                    mode='lines',
                    name=f'{window}-Day StdDev',
                    line=dict(color=colors[i], width=2),
                    hovertemplate=f'<b>Date:</b> %{{x}}<br><b>{window}-Day StdDev:</b> %{{y:.2f}}M<extra></extra>'
                ), row=1, col=1)
            
            # Coefficient of variation
            cv_cols = [col for col in volatility_data.columns if col.startswith('coeff_var_')][:3]
            
            for i, col in enumerate(cv_cols):
                window = col.split('_')[2]
                fig.add_trace(go.Scatter(
                    x=volatility_data.index, y=volatility_data[col],
                    mode='lines',
                    name=f'{window}-Day CV',
                    line=dict(color=colors[i], width=2, dash='dot'),
                    hovertemplate=f'<b>Date:</b> %{{x}}<br><b>{window}-Day CV:</b> %{{y:.3f}}<extra></extra>',
                    showlegend=False
                ), row=2, col=1)
            
            fig.update_layout(
                title=f'System-Wide Flow Volatility Analysis - {granularity.title()}',
                template=self.plotly_theme,
                hovermode='x unified',
                width=1200,
                height=800
            )
            
            fig.update_xaxes(title_text="Date", row=2, col=1)
            fig.update_yaxes(title_text="Standard Deviation (Millions)", row=1, col=1)
            fig.update_yaxes(title_text="Coefficient of Variation", row=2, col=1)
            
            filename = f'system_wide_{granularity}_interactive_volatility.html'
            filepath = self.interactive_dir / filename
            pyo.plot(fig, filename=str(filepath), auto_open=False)
            created_files.append(str(filepath))
        
        return created_files
    
    def _create_static_pipeline_plots(self, pipeline_name: str, safe_name: str, 
                                    granularity: str, raw_data: pd.DataFrame, 
                                    analysis_data: Dict, output_dir: Path) -> List[str]:
        """Create static plots for individual pipeline analysis."""
        created_files = []
        
        # 1. Pipeline trend overview
        fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(16, 10))
        
        dates = raw_data.index
        netflow = raw_data['netflow'] / 1e6
        absolute_flow = raw_data['absolute_flow'] / 1e6
        
        # Net flow
        ax1.plot(dates, netflow, linewidth=1.5, color='steelblue', label='Net Flow')
        ax1.axhline(y=0, color='black', linestyle='-', alpha=0.3)
        ax1.set_title(f'{pipeline_name[:60]}\nNet Flow Trends - {granularity.title()}', 
                     fontsize=12, fontweight='bold')
        ax1.set_ylabel('Net Flow (Millions)', fontsize=10)
        ax1.grid(True, alpha=0.3)
        ax1.legend()
        
        # Absolute flow
        ax2.plot(dates, absolute_flow, linewidth=1.5, color='darkorange', label='Absolute Flow')
        ax2.set_title('Absolute Flow Volume', fontsize=12, fontweight='bold')
        ax2.set_xlabel('Date', fontsize=10)
        ax2.set_ylabel('Absolute Flow (Millions)', fontsize=10)
        ax2.grid(True, alpha=0.3)
        ax2.legend()
        
        plt.setp(ax2.xaxis.get_majorticklabels(), rotation=45)
        plt.tight_layout()
        filename = f'{granularity}_overview.png'
        filepath = output_dir / filename
        plt.savefig(filepath, bbox_inches='tight')
        plt.close()
        created_files.append(str(filepath))
        
        # 2. Moving averages (if available)
        if 'moving_averages' in analysis_data:
            ma_data = analysis_data['moving_averages']
            
            fig, ax = plt.subplots(1, 1, figsize=(16, 8))
            
            ax.plot(ma_data.index, ma_data['original'] / 1e6, linewidth=1, alpha=0.4, 
                   color='lightgray', label='Original')
            
            colors = ['blue', 'red', 'green', 'purple']
            ma_columns = [col for col in ma_data.columns if col.startswith('sma_')][:4]
            
            for i, col in enumerate(ma_columns):
                window = col.split('_')[1]
                ax.plot(ma_data.index, ma_data[col] / 1e6, 
                       linewidth=2, color=colors[i], 
                       label=f'{window}-Period MA')
            
            ax.set_title(f'{pipeline_name[:60]}\nMoving Average Analysis - {granularity.title()}', 
                        fontsize=12, fontweight='bold')
            ax.set_xlabel('Date', fontsize=10)
            ax.set_ylabel('Net Flow (Millions)', fontsize=10)
            ax.legend()
            ax.grid(True, alpha=0.3)
            plt.setp(ax.xaxis.get_majorticklabels(), rotation=45)
            
            plt.tight_layout()
            filename = f'{granularity}_moving_averages.png'
            filepath = output_dir / filename
            plt.savefig(filepath, bbox_inches='tight')
            plt.close()
            created_files.append(str(filepath))
        
        return created_files
    
    def _create_interactive_pipeline_plots(self, pipeline_name: str, safe_name: str,
                                         granularity: str, raw_data: pd.DataFrame,
                                         analysis_data: Dict, output_dir: Path) -> List[str]:
        """Create interactive plots for individual pipeline analysis."""
        created_files = []
        
        # Interactive pipeline dashboard
        fig = make_subplots(
            rows=2, cols=1,
            subplot_titles=('Net Flow', 'Absolute Flow & Transactions'),
            vertical_spacing=0.1
        )
        
        dates = raw_data.index
        netflow = raw_data['netflow'] / 1e6
        absolute_flow = raw_data['absolute_flow'] / 1e6
        transactions = raw_data['transaction_count']
        
        # Net flow
        fig.add_trace(go.Scatter(
            x=dates, y=netflow,
            mode='lines',
            name='Net Flow',
            line=dict(color='steelblue', width=2),
            hovertemplate='<b>Date:</b> %{x}<br><b>Net Flow:</b> %{y:.1f}M<extra></extra>'
        ), row=1, col=1)
        
        # Zero line for net flow
        fig.add_hline(y=0, line_dash="dash", line_color="gray", row=1, col=1)
        
        # Absolute flow
        fig.add_trace(go.Scatter(
            x=dates, y=absolute_flow,
            mode='lines',
            name='Absolute Flow',
            line=dict(color='darkorange', width=2),
            yaxis="y3",
            hovertemplate='<b>Date:</b> %{x}<br><b>Absolute Flow:</b> %{y:.1f}M<extra></extra>'
        ), row=2, col=1)
        
        # Add moving averages if available
        if 'moving_averages' in analysis_data:
            ma_data = analysis_data['moving_averages']
            colors = ['red', 'green', 'purple']
            ma_columns = [col for col in ma_data.columns if col.startswith('sma_')][:3]
            
            for i, col in enumerate(ma_columns):
                window = col.split('_')[1]
                fig.add_trace(go.Scatter(
                    x=ma_data.index, y=ma_data[col] / 1e6,
                    mode='lines',
                    name=f'{window}-Day MA',
                    line=dict(color=colors[i], width=2, dash='dash'),
                    hovertemplate=f'<b>Date:</b> %{{x}}<br><b>{window}-Day MA:</b> %{{y:.1f}}M<extra></extra>'
                ), row=1, col=1)
        
        fig.update_layout(
            title=f'{pipeline_name[:80]}<br>Pipeline Analysis Dashboard - {granularity.title()}',
            template=self.plotly_theme,
            hovermode='x unified',
            showlegend=True,
            width=1200,
            height=800
        )
        
        fig.update_xaxes(title_text="Date", row=2, col=1)
        fig.update_yaxes(title_text="Net Flow (Millions)", row=1, col=1)
        fig.update_yaxes(title_text="Absolute Flow (Millions)", row=2, col=1)
        
        filename = f'{granularity}_interactive_dashboard.html'
        filepath = output_dir / filename
        pyo.plot(fig, filename=str(filepath), auto_open=False)
        created_files.append(str(filepath))
        
        return created_files
    
    def _create_static_comparative_plots(self, pipeline_results: Dict, output_dir: Path) -> List[str]:
        """Create static comparative plots across pipelines."""
        created_files = []
        
        # Extract daily data for top pipelines
        daily_comparison_data = {}
        
        for pipeline, pipeline_data in list(pipeline_results.items())[:10]:  # Top 10 for comparison
            if 'daily' in pipeline_data and 'raw_data' in pipeline_data['daily']:
                daily_data = pipeline_data['daily']['raw_data']
                daily_comparison_data[pipeline[:30]] = daily_data['netflow'] / 1e6  # Truncate name
        
        if len(daily_comparison_data) >= 2:
            # 1. Multi-pipeline comparison
            fig, ax = plt.subplots(1, 1, figsize=(18, 10))
            
            colors = plt.cm.Set3(np.linspace(0, 1, len(daily_comparison_data)))
            
            for i, (pipeline, data) in enumerate(daily_comparison_data.items()):
                ax.plot(data.index, data.values, 
                       linewidth=1, alpha=0.8, color=colors[i], 
                       label=pipeline)
            
            ax.set_title('Top Pipeline Net Flow Comparison\nDaily Trends', 
                        fontsize=14, fontweight='bold')
            ax.set_xlabel('Date', fontsize=12)
            ax.set_ylabel('Net Flow (Millions)', fontsize=12)
            ax.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
            ax.grid(True, alpha=0.3)
            plt.setp(ax.xaxis.get_majorticklabels(), rotation=45)
            
            plt.tight_layout()
            filename = 'top_pipelines_comparison.png'
            filepath = output_dir / filename
            plt.savefig(filepath, bbox_inches='tight')
            plt.close()
            created_files.append(str(filepath))
            
            # 2. Pipeline correlation heatmap
            comparison_df = pd.DataFrame(daily_comparison_data)
            correlation_matrix = comparison_df.corr()
            
            fig, ax = plt.subplots(1, 1, figsize=(12, 10))
            
            mask = np.triu(np.ones_like(correlation_matrix, dtype=bool))
            sns.heatmap(correlation_matrix, mask=mask, annot=True, fmt='.2f',
                       cmap='RdBu_r', center=0, ax=ax, cbar_kws={'label': 'Correlation'})
            
            ax.set_title('Pipeline Net Flow Correlation Matrix\nDaily Data', 
                        fontsize=14, fontweight='bold')
            
            plt.tight_layout()
            filename = 'pipeline_correlation_heatmap.png'
            filepath = output_dir / filename
            plt.savefig(filepath, bbox_inches='tight')
            plt.close()
            created_files.append(str(filepath))
        
        return created_files
    
    def _create_interactive_comparative_plots(self, pipeline_results: Dict, output_dir: Path) -> List[str]:
        """Create interactive comparative plots across pipelines."""
        created_files = []
        
        # Extract daily data for comparison
        daily_comparison_data = {}
        
        for pipeline, pipeline_data in list(pipeline_results.items())[:15]:  # Top 15 for interactive
            if 'daily' in pipeline_data and 'raw_data' in pipeline_data['daily']:
                daily_data = pipeline_data['daily']['raw_data']
                daily_comparison_data[pipeline[:40]] = daily_data['netflow'] / 1e6  # Truncate name
        
        if len(daily_comparison_data) >= 2:
            # Interactive multi-pipeline comparison
            fig = go.Figure()
            
            colors = px.colors.qualitative.Set3
            
            for i, (pipeline, data) in enumerate(daily_comparison_data.items()):
                color = colors[i % len(colors)]
                fig.add_trace(go.Scatter(
                    x=data.index, y=data.values,
                    mode='lines',
                    name=pipeline,
                    line=dict(color=color, width=2),
                    hovertemplate=f'<b>{pipeline}</b><br><b>Date:</b> %{{x}}<br><b>Net Flow:</b> %{{y:.1f}}M<extra></extra>'
                ))
            
            fig.update_layout(
                title='Top Pipeline Net Flow Comparison<br>Interactive Daily Trends',
                xaxis_title='Date',
                yaxis_title='Net Flow (Millions)',
                template=self.plotly_theme,
                hovermode='x unified',
                showlegend=True,
                width=1400,
                height=800,
                legend=dict(orientation="v", yanchor="top", y=1, xanchor="left", x=1.02)
            )
            
            filename = 'top_pipelines_interactive_comparison.html'
            filepath = output_dir / filename
            pyo.plot(fig, filename=str(filepath), auto_open=False)
            created_files.append(str(filepath))
        
        return created_files
    
    def create_dashboard_summary(self, results: Dict) -> str:
        """Create HTML dashboard summary page."""
        print("📋 Creating dashboard summary...")
        
        # Generate dashboard HTML
        dashboard_html = self._generate_dashboard_html(results)
        
        # Save dashboard
        dashboard_path = self.output_dir / 'dashboard_summary.html'
        with open(dashboard_path, 'w') as f:
            f.write(dashboard_html)
        
        print(f"   Dashboard saved to: {dashboard_path}")
        return str(dashboard_path)
    
    def _generate_dashboard_html(self, results: Dict) -> str:
        """Generate comprehensive HTML dashboard."""
        metadata = results.get('metadata', {})
        data_summary = metadata.get('data_summary', {})
        
        html_content = f"""
        <!DOCTYPE html>
        <html>
        <head>
            <title>Natural Gas Pipeline Trend Analysis Dashboard</title>
            <style>
                body {{ font-family: Arial, sans-serif; margin: 20px; background-color: #f5f5f5; }}
                .header {{ background: linear-gradient(135deg, #667eea 0%, #764ba2 100%); color: white; padding: 20px; text-align: center; border-radius: 10px; }}
                .summary {{ background: white; padding: 20px; margin: 20px 0; border-radius: 10px; box-shadow: 0 2px 5px rgba(0,0,0,0.1); }}
                .metrics {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(200px, 1fr)); gap: 15px; margin: 20px 0; }}
                .metric {{ background: white; padding: 15px; border-radius: 8px; box-shadow: 0 2px 5px rgba(0,0,0,0.1); text-align: center; }}
                .metric-value {{ font-size: 24px; font-weight: bold; color: #667eea; }}
                .metric-label {{ font-size: 14px; color: #666; }}
                .section {{ background: white; margin: 20px 0; padding: 20px; border-radius: 10px; box-shadow: 0 2px 5px rgba(0,0,0,0.1); }}
                .pipeline-list {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(300px, 1fr)); gap: 10px; }}
                .pipeline-item {{ background: #f8f9fa; padding: 10px; border-left: 4px solid #667eea; }}
                .nav-links {{ background: white; padding: 15px; margin: 20px 0; border-radius: 10px; box-shadow: 0 2px 5px rgba(0,0,0,0.1); }}
                .nav-links a {{ display: inline-block; margin: 5px 10px; padding: 8px 16px; background: #667eea; color: white; text-decoration: none; border-radius: 5px; }}
                .nav-links a:hover {{ background: #5a67d8; }}
            </style>
        </head>
        <body>
            <div class="header">
                <h1>🏭 Natural Gas Pipeline Trend Analysis Dashboard</h1>
                <p>Comprehensive Analysis Report - Generated {metadata.get('analysis_timestamp', 'N/A')}</p>
            </div>
            
            <div class="metrics">
                <div class="metric">
                    <div class="metric-value">{data_summary.get('total_records', 'N/A'):,}</div>
                    <div class="metric-label">Total Records</div>
                </div>
                <div class="metric">
                    <div class="metric-value">{len(data_summary.get('top_pipelines', []))}</div>
                    <div class="metric-label">Top Pipelines Analyzed</div>
                </div>
                <div class="metric">
                    <div class="metric-value">{data_summary.get('total_pipelines', 'N/A')}</div>
                    <div class="metric-label">Total Pipelines</div>
                </div>
                <div class="metric">
                    <div class="metric-value">{(pd.to_datetime(data_summary.get('date_range', {}).get('end', '2025-01-01')) - pd.to_datetime(data_summary.get('date_range', {}).get('start', '2022-01-01'))).days}</div>
                    <div class="metric-label">Analysis Period (Days)</div>
                </div>
            </div>
            
            <div class="nav-links">
                <h3>📊 Quick Navigation</h3>
                <a href="static_plots/">Static Visualizations</a>
                <a href="interactive_plots/">Interactive Charts</a>
                <a href="system_wide/">System-Wide Analysis</a>
                <a href="individual_pipelines/">Pipeline-Specific Analysis</a>
                <a href="comparative/">Comparative Analysis</a>
            </div>
            
            <div class="section">
                <h2>📈 Analysis Overview</h2>
                <p>This comprehensive trend analysis examines natural gas pipeline netflow patterns across multiple temporal granularities and statistical dimensions.</p>
                
                <h3>Key Analysis Components:</h3>
                <ul>
                    <li><strong>System-Wide Trends:</strong> Aggregate network behavior and seasonal patterns</li>
                    <li><strong>Individual Pipeline Profiles:</strong> Deep-dive analysis of top-performing pipelines</li>
                    <li><strong>Comparative Analysis:</strong> Cross-pipeline performance and correlation studies</li>
                    <li><strong>Statistical Methods:</strong> Moving averages, seasonal decomposition, volatility analysis</li>
                    <li><strong>Directional Analysis:</strong> Receipt vs. delivery pattern analysis</li>
                </ul>
            </div>
            
            <div class="section">
                <h2>🏭 Top Analyzed Pipelines</h2>
                <div class="pipeline-list">
        """
        
        # Add pipeline list
        for i, pipeline in enumerate(data_summary.get('top_pipelines', [])[:20], 1):
            html_content += f"""
                    <div class="pipeline-item">
                        <strong>#{i}:</strong> {pipeline[:60]}
                    </div>
            """
        
        html_content += """
                </div>
            </div>
            
            <div class="section">
                <h2>📊 Analysis Methods Applied</h2>
                <div class="metrics">
                    <div class="metric">
                        <div class="metric-value">✓</div>
                        <div class="metric-label">Moving Averages</div>
                    </div>
                    <div class="metric">
                        <div class="metric-value">✓</div>
                        <div class="metric-label">Seasonal Decomposition</div>
                    </div>
                    <div class="metric">
                        <div class="metric-value">✓</div>
                        <div class="metric-label">Volatility Analysis</div>
                    </div>
                    <div class="metric">
                        <div class="metric-value">✓</div>
                        <div class="metric-label">Growth Analysis</div>
                    </div>
                    <div class="metric">
                        <div class="metric-value">✓</div>
                        <div class="metric-label">Change Point Detection</div>
                    </div>
                    <div class="metric">
                        <div class="metric-value">✓</div>
                        <div class="metric-label">Trend Strength</div>
                    </div>
                </div>
            </div>
            
            <div class="section">
                <h2>🔗 Generated Outputs</h2>
                <p>The analysis has generated comprehensive outputs in multiple formats:</p>
                <ul>
                    <li><strong>CSV/Excel Files:</strong> Raw data, aggregations, and statistical results</li>
                    <li><strong>Static Visualizations:</strong> PNG charts for reports and presentations</li>
                    <li><strong>Interactive Charts:</strong> HTML dashboards with drill-down capabilities</li>
                    <li><strong>Comparative Analysis:</strong> Cross-pipeline performance comparisons</li>
                    <li><strong>JSON Metadata:</strong> Analysis configuration and summary statistics</li>
                </ul>
            </div>
            
            <div class="summary">
                <p><strong>Analysis Period:</strong> {data_summary.get('date_range', {}).get('start', 'N/A')} to {data_summary.get('date_range', {}).get('end', 'N/A')}</p>
                <p><strong>Data Source:</strong> Canonical pipeline dataset with entity resolution applied</p>
                <p><strong>Generated:</strong> {metadata.get('analysis_timestamp', 'N/A')}</p>
            </div>
        </body>
        </html>
        """
        
        return html_content
