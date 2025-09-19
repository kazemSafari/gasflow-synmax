#!/usr/bin/env python3
"""
News Search Dashboard - Timeline Storytelling with Entity Deep-Dive

Integrates news search results with canonical operational data to create
compelling narratives about pipeline incidents and their operational impact.

Features:
- Single entity view with dropdown selection (ranked by news volume)
- Daily aggregated timeline showing netflow with news annotations
- Interactive Dash dashboard for story exploration
- Timeline storytelling approach combining news events with operational data

API Integration:
This module is designed for integration with the NewsAgent class in src/agent/news_agent.py.
The PipelineStoryDashboard class provides programmatic access to data loading and analysis
functions that can be called by automated agents for news analysis and causal inference.

Key Integration Points:
- PipelineStoryDashboard.load_entity_news(): Load news data for specific entities
- PipelineStoryDashboard.get_entity_operational_data(): Get operational metrics by entity
- PipelineStoryDashboard.create_story_timeline(): Generate timeline visualizations
- create_dashboard_app(): Create the interactive Dash web application

Usage by Agents:
```python
from news_search.story_dashboard import PipelineStoryDashboard
dashboard = PipelineStoryDashboard()
news_df = dashboard.load_entity_news(entity_name, entity_slug)
operational_df = dashboard.get_entity_operational_data(entity_name)
```
"""

import json
import sys
from datetime import datetime, timedelta
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Any

import dash
from dash import dcc, html, Input, Output, callback
import pandas as pd
import polars as pl
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from utils.paths import get_repo_root, news_search_output_dir, keep_dir, get_canonical_data_file


class PipelineStoryDashboard:
    """Dashboard for pipeline incident storytelling with news integration"""
    
    def __init__(self):
        self.repo_root = get_repo_root()
        self.news_results_dir = keep_dir() / "news_search" / "canonical_entities"
        self.canonical_data_path = get_canonical_data_file()
        
        # Cache for loaded data
        self._canonical_data = None
        self._news_entities = None
        
    def load_canonical_data(self) -> pl.DataFrame:
        """Load canonical pipeline dataset with lazy loading"""
        if self._canonical_data is None:
            print("Loading canonical dataset...")
            self._canonical_data = pl.read_parquet(self.canonical_data_path)
            print(f"✓ Loaded {len(self._canonical_data)} records")
        return self._canonical_data
    
    def get_entities_with_news(self) -> pd.DataFrame:
        """Get ranked list of entities with news results"""
        if self._news_entities is None:
            index_file = self.news_results_dir / "index.csv"
            df_index = pd.read_csv(index_file)
            
            # Filter entities with news and sort by volume
            entities_with_news = (df_index[df_index['results'] > 0]
                                .sort_values('results', ascending=False)
                                .reset_index(drop=True))
            
            self._news_entities = entities_with_news
            print(f"✓ Found {len(entities_with_news)} entities with news")
            
        return self._news_entities
    
    def load_entity_news(self, entity: str, slug: str) -> pd.DataFrame:
        """Load news data for a specific entity"""
        try:
            news_file = self.news_results_dir / slug / "news.csv"
            if news_file.exists():
                df_news = pd.read_csv(news_file)
                df_news['published_ymd'] = pd.to_datetime(df_news['published_ymd'])
                return df_news
            else:
                print(f"⚠️ News file not found for {entity}")
                return pd.DataFrame()
        except Exception as e:
            print(f"✗ Error loading news for {entity}: {e}")
            return pd.DataFrame()
    
    def get_entity_operational_data(self, entity: str, start_date: str = "2022-01-01", 
                                  end_date: str = "2025-07-31") -> pd.DataFrame:
        """Get operational data for entity with daily aggregation"""
        try:
            canonical_df = self.load_canonical_data()
            
            # Filter by entity and date range
            entity_data = (canonical_df
                         .filter(
                             (pl.col('er_pipeline_name_canonical') == entity) |
                             (pl.col('pipeline_name').str.to_lowercase() == entity.lower())
                         )
                         .filter(
                             pl.col('eff_gas_day').is_between(
                                 datetime.strptime(start_date, "%Y-%m-%d"),
                                 datetime.strptime(end_date, "%Y-%m-%d")
                             )
                         ))
            
            if len(entity_data) == 0:
                print(f"⚠️ No operational data found for {entity}")
                return pd.DataFrame()
            
            # Daily aggregation for netflow analysis
            daily_agg = (entity_data
                        .group_by('eff_gas_day')
                        .agg([
                            pl.col('scheduled_quantity').sum().alias('total_scheduled_quantity'),
                            pl.col('scheduled_quantity').mean().alias('avg_scheduled_quantity'),
                            pl.col('scheduled_quantity').count().alias('transaction_count'),
                            # Net flow calculation: positive = delivery, negative = receipt
                            (pl.col('scheduled_quantity') * pl.col('rec_del_sign')).sum().alias('net_flow'),
                            pl.col('rec_del_sign').filter(pl.col('rec_del_sign') == 1).sum().alias('delivery_transactions'),
                            pl.col('rec_del_sign').filter(pl.col('rec_del_sign') == -1).sum().abs().alias('receipt_transactions')
                        ])
                        .sort('eff_gas_day'))
            
            return daily_agg.to_pandas()
            
        except Exception as e:
            print(f"✗ Error loading operational data for {entity}: {e}")
            return pd.DataFrame()
    
    def create_story_timeline(self, entity: str, slug: str) -> Tuple[go.Figure, Dict[str, Any]]:
        """Create integrated timeline showing operational data with news annotations"""
        
        # Load data
        df_news = self.load_entity_news(entity, slug)
        df_operational = self.get_entity_operational_data(entity)
        
        if df_operational.empty:
            # Return empty figure with message
            fig = go.Figure()
            fig.add_annotation(
                text=f"No operational data available for {entity}",
                xref="paper", yref="paper", x=0.5, y=0.5,
                showarrow=False, font=dict(size=16)
            )
            return fig, {"news_count": len(df_news), "operational_days": 0}
        
        # Create subplot with secondary y-axis for different metrics
        fig = make_subplots(
            rows=2, cols=1,
            subplot_titles=('Net Flow Over Time', 'Transaction Volume & Count'),
            vertical_spacing=0.12,
            specs=[[{"secondary_y": True}], [{"secondary_y": True}]]
        )
        
        # Plot 1: Net Flow (primary metric)
        fig.add_trace(
            go.Scatter(
                x=df_operational['eff_gas_day'], 
                y=df_operational['net_flow'],
                mode='lines',
                name='Net Flow',
                line=dict(color='blue', width=2),
                hovertemplate='<b>%{fullData.name}</b><br>Date: %{x}<br>Net Flow: %{y:,.0f}<extra></extra>'
            ),
            row=1, col=1
        )
        
        # Plot 2: Total scheduled quantity
        fig.add_trace(
            go.Scatter(
                x=df_operational['eff_gas_day'],
                y=df_operational['total_scheduled_quantity'], 
                mode='lines',
                name='Total Scheduled',
                line=dict(color='green', width=2),
                hovertemplate='<b>%{fullData.name}</b><br>Date: %{x}<br>Volume: %{y:,.0f}<extra></extra>'
            ),
            row=2, col=1
        )
        
        # Plot 3: Transaction count (secondary y-axis)
        fig.add_trace(
            go.Scatter(
                x=df_operational['eff_gas_day'],
                y=df_operational['transaction_count'],
                mode='lines',
                name='Transaction Count',
                line=dict(color='orange', width=1, dash='dot'),
                yaxis='y4',
                hovertemplate='<b>%{fullData.name}</b><br>Date: %{x}<br>Transactions: %{y}<extra></extra>'
            ),
            row=2, col=1, secondary_y=True
        )
        
        # Add news annotations
        if not df_news.empty:
            for _, news_item in df_news.iterrows():
                news_date = news_item['published_ymd']
                
                # Find closest operational data point
                if not df_operational.empty:
                    closest_op_date = df_operational.loc[
                        (df_operational['eff_gas_day'] - news_date).abs().idxmin(), 
                        'eff_gas_day'
                    ]
                    
                    # Add annotation to both subplots
                    for row in [1, 2]:
                        fig.add_annotation(
                            x=news_date,
                            y=df_operational[df_operational['eff_gas_day'] == closest_op_date]['net_flow'].iloc[0] if row == 1 
                              else df_operational[df_operational['eff_gas_day'] == closest_op_date]['total_scheduled_quantity'].iloc[0],
                            text="📰",
                            showarrow=True,
                            arrowhead=2,
                            arrowsize=1,
                            arrowwidth=2,
                            arrowcolor="red",
                            ax=0,
                            ay=-30,
                            row=row,
                            col=1,
                            hovertext=f"News: {news_item['title'][:50]}..."
                        )
        
        # Update layout
        fig.update_layout(
            title=dict(
                text=f"📊 {entity.title()} - Operational Timeline with News Events",
                x=0.5,
                font=dict(size=16)
            ),
            showlegend=True,
            height=700,
            hovermode='x unified'
        )
        
        # Update axes labels
        fig.update_xaxes(title_text="Date", row=2, col=1)
        fig.update_yaxes(title_text="Net Flow", row=1, col=1)
        fig.update_yaxes(title_text="Scheduled Quantity", row=2, col=1)
        fig.update_yaxes(title_text="Transaction Count", row=2, col=1, secondary_y=True)
        
        # Summary statistics
        summary = {
            "entity": entity,
            "news_count": len(df_news),
            "operational_days": len(df_operational),
            "date_range": {
                "start": df_operational['eff_gas_day'].min() if not df_operational.empty else None,
                "end": df_operational['eff_gas_day'].max() if not df_operational.empty else None
            },
            "total_scheduled": df_operational['total_scheduled_quantity'].sum() if not df_operational.empty else 0,
            "avg_net_flow": df_operational['net_flow'].mean() if not df_operational.empty else 0
        }
        
        return fig, summary
    
    def create_news_summary_table(self, entity: str, slug: str) -> pd.DataFrame:
        """Create a summary table of news events for the entity"""
        df_news = self.load_entity_news(entity, slug)
        
        if df_news.empty:
            return pd.DataFrame(columns=['Date', 'Title', 'Source'])
        
        # Prepare summary table
        news_summary = df_news.copy()
        news_summary = news_summary.sort_values('published_ymd', ascending=False)
        news_summary['short_title'] = news_summary['title'].str[:80] + '...'
        
        return news_summary[['published_ymd', 'short_title', 'source', 'url']].rename(columns={
            'published_ymd': 'Date',
            'short_title': 'Title',
            'source': 'Source',
            'url': 'URL'
        })


def create_dashboard_app():
    """Create and configure the Dash application"""
    
    # Initialize dashboard
    dashboard = PipelineStoryDashboard()
    
    # Get entities with news for dropdown
    entities_df = dashboard.get_entities_with_news()
    
    # Create dropdown options (ranked by news volume)
    dropdown_options = []
    for _, row in entities_df.iterrows():
        dropdown_options.append({
            'label': f"{row['entity'].title()} ({row['results']} articles)",
            'value': f"{row['entity']}|{row['slug']}"
        })
    
    # Initialize Dash app
    app = dash.Dash(__name__)
    
    # Layout
    app.layout = html.Div([
        html.Div([
            html.H1("🧘‍♀️ Pipeline Story Dashboard", 
                   style={'textAlign': 'center', 'marginBottom': '30px'}),
            html.H3("Timeline Storytelling: News Events + Operational Data", 
                   style={'textAlign': 'center', 'color': '#666', 'marginBottom': '40px'}),
            
            # Entity selector
            html.Div([
                html.Label("Select Pipeline Entity:", style={'fontWeight': 'bold', 'marginBottom': '10px'}),
                dcc.Dropdown(
                    id='entity-dropdown',
                    options=dropdown_options,
                    value=dropdown_options[0]['value'] if dropdown_options else None,
                    style={'marginBottom': '20px'}
                )
            ], style={'width': '100%', 'marginBottom': '30px'}),
            
            # Main timeline chart
            dcc.Graph(id='timeline-chart', style={'marginBottom': '30px'}),
            
            # Summary cards
            html.Div(id='summary-cards', style={'marginBottom': '30px'}),
            
            # News summary table
            html.Div([
                html.H4("📰 Recent News Events", style={'marginBottom': '15px'}),
                html.Div(id='news-table')
            ])
            
        ], style={'margin': '40px'})
    ])
    
    # Callbacks
    @app.callback(
        [Output('timeline-chart', 'figure'),
         Output('summary-cards', 'children'),
         Output('news-table', 'children')],
        [Input('entity-dropdown', 'value')]
    )
    def update_dashboard(selected_value):
        if not selected_value:
            empty_fig = go.Figure()
            empty_fig.add_annotation(text="Please select an entity", xref="paper", yref="paper", 
                                   x=0.5, y=0.5, showarrow=False)
            return empty_fig, html.Div(), html.Div()
        
        entity, slug = selected_value.split('|')
        
        # Create timeline
        fig, summary = dashboard.create_story_timeline(entity, slug)
        
        # Create summary cards
        cards = html.Div([
            html.Div([
                html.H4(f"{summary['news_count']}", style={'margin': '0', 'color': '#e74c3c'}),
                html.P("News Articles", style={'margin': '0', 'fontSize': '14px'})
            ], className='summary-card', style={
                'textAlign': 'center', 'padding': '20px', 'border': '1px solid #ddd',
                'borderRadius': '8px', 'backgroundColor': '#f9f9f9', 'width': '150px', 'display': 'inline-block', 'margin': '10px'
            }),
            
            html.Div([
                html.H4(f"{summary['operational_days']}", style={'margin': '0', 'color': '#3498db'}),
                html.P("Operational Days", style={'margin': '0', 'fontSize': '14px'})
            ], className='summary-card', style={
                'textAlign': 'center', 'padding': '20px', 'border': '1px solid #ddd',
                'borderRadius': '8px', 'backgroundColor': '#f9f9f9', 'width': '150px', 'display': 'inline-block', 'margin': '10px'
            }),
            
            html.Div([
                html.H4(f"{summary.get('avg_net_flow', 0):,.0f}", style={'margin': '0', 'color': '#27ae60'}),
                html.P("Avg Net Flow", style={'margin': '0', 'fontSize': '14px'})
            ], className='summary-card', style={
                'textAlign': 'center', 'padding': '20px', 'border': '1px solid #ddd',
                'borderRadius': '8px', 'backgroundColor': '#f9f9f9', 'width': '150px', 'display': 'inline-block', 'margin': '10px'
            })
        ])
        
        # Create news table
        news_df = dashboard.create_news_summary_table(entity, slug)
        if not news_df.empty:
            news_table = html.Table([
                html.Thead([
                    html.Tr([html.Th(col) for col in ['Date', 'Title', 'Source']])
                ]),
                html.Tbody([
                    html.Tr([
                        html.Td(row['Date'].strftime('%Y-%m-%d') if pd.notna(row['Date']) else ''),
                        html.Td(row['Title'][:60] + '...' if len(str(row['Title'])) > 60 else row['Title']),
                        html.Td(row['Source'])
                    ]) for _, row in news_df.head(10).iterrows()
                ])
            ], style={'width': '100%', 'borderCollapse': 'collapse', 'border': '1px solid #ddd'})
        else:
            news_table = html.P("No news data available for this entity.")
        
        return fig, cards, news_table
    
    return app


if __name__ == "__main__":
    print("🧘‍♀️ Starting Pipeline Story Dashboard...")
    print("Integrating news search results with canonical operational data...")
    
    app = create_dashboard_app()
    
    print("\n✓ Dashboard ready!")
    print("📊 Features:")
    print("  - Single entity view with dropdown (ranked by news volume)")
    print("  - Daily aggregated netflow timeline with news annotations")
    print("  - Timeline storytelling: operational data + news events")
    print("  - Interactive exploration of pipeline incidents")
    
    # Get port from centralized config
    from utils.dashboard_ports import get_dashboard_port, get_dashboard_host
    port = get_dashboard_port('news_search')
    host = get_dashboard_host()
    
    print(f"\n🚀 Starting server at http://{host}:{port}")
    app.run(debug=True, port=port, host=host)
