#!/usr/bin/env python3
"""
Pipeline Gas Flow Visualization Dashboard
🧘‍♀️ Fast-loading Dash dashboard using precomputed data

This optimized version loads precomputed results from KEEP/gas_flow/
instead of performing heavy real-time computations on the 302MB dataset.

Performance improvements:
- Loads ~50KB cached data instead of 302MB raw data
- No real-time groupby operations
- Sub-second startup time
- Instant chart rendering

Usage:
    python -m src.pipeline_gas_flow.dashboard_optimized
"""

import dash
from dash import dcc, html, Input, Output, callback
import dash_bootstrap_components as dbc
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import pandas as pd
import numpy as np
import json
from pathlib import Path
from typing import Dict, Any
import warnings
warnings.filterwarnings('ignore')

import sys
sys.path.insert(0, str(Path(__file__).parent.parent))

from utils.paths import get_repo_root, keep_dir

# Dark theme styling
PLOT_BGCOLOR = '#2f2f2f'  # Gray plot background
PAPER_BGCOLOR = '#1e1e1e'  # Black overall background
TEXT_COLOR = '#ffffff'
GRID_COLOR = '#444444'

# Plotly template for consistent dark styling
PLOTLY_TEMPLATE = {
    'layout': {
        'paper_bgcolor': PAPER_BGCOLOR,
        'plot_bgcolor': PLOT_BGCOLOR,
        'font': {'color': TEXT_COLOR},
        'colorway': ['#636EFA', '#EF553B', '#00CC96', '#AB63FA', '#FFA15A', '#19D3F3', '#FF6692', '#B6E880'],
        'xaxis': {
            'gridcolor': GRID_COLOR,
            'linecolor': GRID_COLOR,
            'zerolinecolor': GRID_COLOR
        },
        'yaxis': {
            'gridcolor': GRID_COLOR, 
            'linecolor': GRID_COLOR,
            'zerolinecolor': GRID_COLOR
        }
    }
}


class OptimizedGasFlowDashboard:
    """Fast dashboard using precomputed data."""
    
    def __init__(self):
        self.cache_dir = keep_dir() / "gas_flow"
        self.precomputed_data = {}
        self.load_precomputed_data()
    
    def load_precomputed_data(self):
        """Load all precomputed data from cache."""
        print("📁 Loading precomputed data...")
        
        cache_files = [
            'category_analysis.json',
            'state_analysis.json', 
            'detailed_state_stats.json',
            'regional_data.json',
            'metadata.json'
        ]
        
        total_size = 0
        for cache_file in cache_files:
            filepath = self.cache_dir / cache_file
            if filepath.exists():
                with open(filepath, 'r') as f:
                    component_name = cache_file.replace('.json', '')
                    self.precomputed_data[component_name] = json.load(f)
                
                file_size = filepath.stat().st_size
                total_size += file_size
                print(f"  ✅ {cache_file}: {file_size / 1024:.1f} KB")
            else:
                print(f"  ❌ Missing: {cache_file}")
                print(f"     Run: python src/pipeline_gas_flow/precompute_data.py")
                raise FileNotFoundError(f"Precomputed data missing: {cache_file}")
        
        print(f"📊 Total cache loaded: {total_size / 1024:.1f} KB")
        print(f"⚡ Cache loading completed - dashboard ready!")
    
    def create_transaction_flow_chart(self):
        """Create net flow by category chart from precomputed data."""
        category_data = self.precomputed_data['category_analysis']['category_netflow']
        
        # Convert to DataFrame for plotting
        df = pd.DataFrame.from_dict(category_data, orient='index')
        df = df.sort_values('net_flow', ascending=True)
        
        fig = go.Figure()
        colors = ['#EF553B' if x < 0 else '#00CC96' for x in df['net_flow']]
        
        fig.add_trace(go.Bar(
            orientation='h',
            y=df.index,
            x=df['net_flow'],
            marker_color=colors,
            text=[f'{val:,.0f}' for val in df['net_flow']],
            textposition='outside',
            name='Net Flow'
        ))
        
        fig.add_vline(x=0, line_dash="dash", line_color="gray", annotation_text="Balanced")
        
        fig.update_layout(
            title='Net Flow by Category (Receipt - Delivery)',
            xaxis_title='Net Flow (Positive = Net Receipts, Negative = Net Deliveries)',
            yaxis_title='Category',
            template=PLOTLY_TEMPLATE,
            height=500,
            showlegend=False
        )
        
        return fig
    
    def create_flow_balance_chart(self):
        """Create flow balance distribution chart from precomputed data."""
        flow_balance_data = self.precomputed_data['state_analysis']['flow_balance_distribution']
        
        fig = px.bar(
            x=list(flow_balance_data.keys()),
            y=list(flow_balance_data.values()),
            title='State Flow Balance Distribution',
            labels={'x': 'Flow Type', 'y': 'Number of States'},
            template=PLOTLY_TEMPLATE
        )
        fig.update_layout(height=350)
        
        return fig
    
    def create_flow_patterns_scatter(self):
        """Create gas flow patterns scatter plot from precomputed data."""
        state_stats_data = self.precomputed_data['detailed_state_stats']['state_stats']
        
        # Convert to DataFrame
        df = pd.DataFrame.from_dict(state_stats_data, orient='index')
        df = df.reset_index().rename(columns={'index': 'state_abb'})
        
        # Consistent color mapping
        color_map = {
            'Major Producer': '#228B22',
            'Balanced/Minor Producer': '#FF6347', 
            'Balanced': '#1E90FF',
            'Major Consumer': '#FF1493'
        }
        category_order = ["Major Producer", "Balanced/Minor Producer", "Balanced", "Major Consumer"]
        
        fig = px.scatter(
            df,
            x='total_volume_billions',
            y='net_flow',
            color='flow_type_consistent',
            size='unique_locations',
            hover_name='state_name',
            title='Gas Flow Patterns: Production vs Consumption',
            color_discrete_map=color_map,
            template=PLOTLY_TEMPLATE,
            category_orders={"flow_type_consistent": category_order}
        )
        
        fig.add_hline(y=0, line_dash="dash", line_color="gray", annotation_text="Balanced Flow")
        fig.update_layout(height=500)
        
        return fig
    
    def create_infrastructure_scatter(self):
        """Create infrastructure distribution scatter plot from precomputed data."""
        state_stats_data = self.precomputed_data['detailed_state_stats']['state_stats']
        
        # Convert to DataFrame
        df = pd.DataFrame.from_dict(state_stats_data, orient='index')
        df = df.reset_index().rename(columns={'index': 'state_abb'})
        
        # Consistent color mapping
        color_map = {
            'Major Producer': '#228B22',
            'Balanced/Minor Producer': '#FF6347',
            'Balanced': '#1E90FF',
            'Major Consumer': '#FF1493'
        }
        category_order = ["Major Producer", "Balanced/Minor Producer", "Balanced", "Major Consumer"]
        
        fig = px.scatter(
            df,
            x='unique_locations',
            y='unique_pipelines',
            color='flow_type_consistent',
            size=df['net_flow'].abs(),
            hover_name='state_name',
            title='Infrastructure Distribution by State (Size = Net Flow Magnitude)',
            labels={
                'unique_locations': 'Number of Locations',
                'unique_pipelines': 'Number of Pipelines'
            },
            color_discrete_map=color_map,
            template=PLOTLY_TEMPLATE,
            category_orders={"flow_type_consistent": category_order}
        )
        fig.update_layout(height=500)
        
        return fig
    
    def create_top_states_bar_chart(self):
        """Create top 15 states by net flow bar chart from precomputed data."""
        state_stats_data = self.precomputed_data['detailed_state_stats']['state_stats']
        
        # Convert to DataFrame
        df = pd.DataFrame.from_dict(state_stats_data, orient='index')
        df = df.reset_index().rename(columns={'index': 'state_abb'})
        
        # Get top 15 by absolute net flow
        top_15 = df.reindex(df['net_flow'].abs().sort_values(ascending=False).index).head(15)
        
        # Consistent color mapping
        color_map = {
            'Major Producer': '#228B22',
            'Balanced/Minor Producer': '#FF6347', 
            'Balanced': '#1E90FF',
            'Major Consumer': '#FF1493'
        }
        category_order = ["Major Producer", "Balanced/Minor Producer", "Balanced", "Major Consumer"]
        
        fig = px.bar(
            top_15,
            x='state_abb',
            y='net_flow',
            color='flow_type_consistent',
            hover_name='state_name',
            title='Top 15 States by Net Flow (Receipt - Delivery)',
            color_discrete_map=color_map,
            template=PLOTLY_TEMPLATE,
            category_orders={"flow_type_consistent": category_order}
        )
        fig.update_layout(
            height=500, 
            xaxis_tickangle=-45,
            legend=dict(traceorder="normal")
        )
        fig.add_hline(y=0, line_dash="dash", line_color="gray", annotation_text="Balanced Flow")
        
        return fig
    
    def create_interactive_map(self):
        """Create interactive state flow map from precomputed data."""
        state_stats_data = self.precomputed_data['detailed_state_stats']['state_stats']
        
        # Convert to DataFrame
        df = pd.DataFrame.from_dict(state_stats_data, orient='index')
        df = df.reset_index().rename(columns={'index': 'state_abb'})
        
        # Consistent color mapping
        color_map = {
            'Major Producer': '#228B22',
            'Balanced/Minor Producer': '#FF6347',
            'Balanced': '#1E90FF',
            'Major Consumer': '#FF1493'
        }
        category_order = ["Major Producer", "Balanced/Minor Producer", "Balanced", "Major Consumer"]
        
        fig = px.choropleth(
            df,
            locations='state_abb',
            color='flow_type_consistent',
            hover_name='state_name',
            locationmode='USA-states',
            color_discrete_map=color_map,
            title='Gas Flow Interactive Map (State Flow Types)',
            template=PLOTLY_TEMPLATE,
            category_orders={"flow_type_consistent": category_order}
        )
        
        # Add scatter markers for net flow magnitude  
        fig.add_trace(go.Scattergeo(
            locationmode='USA-states',
            locations=df['state_abb'],
            text=df['state_abb'],
            mode='markers+text',
            marker=dict(
                size=df['net_flow'].abs()/50000 + 5,  # Size by net flow magnitude
                color=df['flow_type_consistent'].map(color_map),
                line=dict(width=1, color='white')
            ),
            textposition="middle center",
            showlegend=False,
            hovertext=df.apply(lambda x: 
                f"{x['state_name']}<br>Flow Type: {x['flow_type_consistent']}<br>"
                f"Net Flow: {x['net_flow']:,}<br>"
                f"Receipt Ratio: {x['receipt_ratio']:.1f}%", axis=1
            ),
            hoverinfo='text'
        ))
        
        fig.update_geos(scope='usa')
        fig.update_layout(
            height=500,
            legend=dict(traceorder="normal")
        )
        
        return fig


def create_optimized_dashboard_app():
    """Create the optimized dashboard app."""
    dashboard = OptimizedGasFlowDashboard()
    
    # Initialize Dash app
    app = dash.Dash(
        __name__,
        external_stylesheets=[dbc.themes.DARKLY],
        title="Pipeline Gas Flow Dashboard (Optimized)"
    )
    
    # Pre-generate all static figures (since data is precomputed)
    transaction_flow_fig = dashboard.create_transaction_flow_chart()
    flow_balance_fig = dashboard.create_flow_balance_chart()
    flow_patterns_fig = dashboard.create_flow_patterns_scatter()
    infrastructure_fig = dashboard.create_infrastructure_scatter()
    top_states_fig = dashboard.create_top_states_bar_chart()
    interactive_map_fig = dashboard.create_interactive_map()
    
    # Dashboard layout
    app.layout = dbc.Container([
        
        # Header
        dbc.Row([
            dbc.Col([
                html.P("Net Flow = Receipt Transactions - Delivery Transactions (Positive = Net Exporter, Negative = Net Importer)", 
                       className="text-center text-info mb-4", 
                       style={'fontSize': '18px', 'fontWeight': 'bold'})
            ])
        ]),
        
        # Section 1: Transaction Flow Analysis
        dbc.Row([
            dbc.Col([
                dcc.Graph(figure=transaction_flow_fig, style={'height': '500px'})
            ])
        ], className="mb-4"),
        
        # Section 2: Geographic Analysis
        dbc.Row([
            dbc.Col([
                dcc.Graph(figure=flow_balance_fig, style={'height': '350px'})
            ])
        ], className="mb-4"),
        
        # Section 3: Interactive Analysis Selection
        dbc.Row([
            dbc.Col([
                dcc.Dropdown(
                    id='analysis-dropdown',
                    options=[
                        {'label': '🔄 Gas Flow Pattern: Production vs Consumption', 'value': 'flow_patterns'},
                        {'label': '🏗️ Infrastructure Distribution by State', 'value': 'infrastructure'}
                    ],
                    value='flow_patterns',
                    style={'color': 'black'}
                )
            ])
        ]),
        dbc.Row([
            dbc.Col([
                dcc.Graph(id='interactive-scatter-plot', style={'height': '500px'})
            ])
        ], className="mb-4"),
        
        # Section 4: State Flow Analysis 
        dbc.Row([
            dbc.Col([
                dcc.Graph(figure=top_states_fig, style={'height': '500px'})
            ], width=6),
            dbc.Col([
                dcc.Graph(figure=interactive_map_fig, style={'height': '500px'})
            ], width=6)
        ], className="mb-4"),
        
        # Performance info
        dbc.Row([
            dbc.Col([
                html.Div([
                    html.P("📊 Performance Metrics:", 
                           style={'fontSize': '20px', 'fontWeight': 'bold', 'color': '#00FF00'}),
                    html.P(f"• Cache Size: {dashboard.precomputed_data.get('metadata', {}).get('total_cache_size_kb', 'N/A')} KB", 
                           style={'fontSize': '16px', 'color': '#ffffff'}),
                    html.P(f"• Preprocessing Time: {dashboard.precomputed_data.get('metadata', {}).get('total_computation_time', 'N/A')} seconds", 
                           style={'fontSize': '16px', 'color': '#ffffff'}),
                    html.P("• Dashboard Load Time: Sub-second ⚡", 
                           style={'fontSize': '16px', 'color': '#ffffff'}),
                ], style={'backgroundColor': '#1a1a1a', 'padding': '20px', 'borderRadius': '8px'})
            ])
        ])
        
    ], fluid=True, style={'backgroundColor': PAPER_BGCOLOR, 'minHeight': '100vh'})
    
    # Callback for interactive scatter plot
    @app.callback(
        Output('interactive-scatter-plot', 'figure'),
        Input('analysis-dropdown', 'value')
    )
    def update_scatter_plot(selected_analysis):
        if selected_analysis == 'flow_patterns':
            return flow_patterns_fig
        else:
            return infrastructure_fig
    
    return app


if __name__ == '__main__':
    # Load port configuration
    config_path = get_repo_root() / "config" / "dashboard_ports.json"
    with open(config_path, 'r') as f:
        config = json.load(f)
    
    port = config['dashboard_ports']['pipeline_gas_flow']['port']
    host = config['host']
    
    print(f"🚀 Starting Optimized Pipeline Gas Flow Dashboard...")
    print(f"⚡ Using precomputed data for instant loading")
    print(f"🌐 URL: http://{host}:{port}")
    
    app = create_optimized_dashboard_app()
    app.run(debug=True, host=host, port=port)
