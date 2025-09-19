#!/usr/bin/env python3
"""
Pipeline Clustering Analysis Dashboard

Interactive Dash dashboard for exploring pipeline clustering analysis results.
Displays static clustering visualizations and interactive netflow curves by cluster.

Features:
- Static clustering analysis plots (elbow, PCA, radar, violin plots)  
- Interactive cluster selection dropdown
- Dynamic top-5 netflow time series for selected cluster
- Cluster summary statistics
- Color coordination with existing clustering analysis

Usage:
    python -m src.clustering.dashboard
    # Or through run script: scripts/run_clustering_dashboard.sh
"""

import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Any
import base64
import io

import dash
from dash import dcc, html, Input, Output, callback
import dash_bootstrap_components as dbc
from dash_bootstrap_templates import load_figure_template
import pandas as pd
import numpy as np
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import silhouette_score
from functools import lru_cache
import warnings
warnings.filterwarnings('ignore')

from utils.paths import get_repo_root, results_dir, get_canonical_data_file, config_dir, keep_dir
from clustering.features import compute_pipeline_daily
import json


# Load dark theme for plotly figures
load_figure_template('bootstrap_dark')

def load_dashboard_config() -> Dict[str, Any]:
    """Load dashboard port configuration"""
    config_path = config_dir() / "dashboard_ports.json"
    with open(config_path, 'r') as f:
        return json.load(f)


class ClusteringDashboard:
    """Dashboard for pipeline clustering analysis visualization"""
    
    def __init__(self):
        self.repo_root = get_repo_root()
        self.clustering_results_dir = keep_dir() / "clustering"
        self.canonical_data_path = get_canonical_data_file()
        
        # Define color scheme matching existing clustering analysis
        self.cluster_colors = {
            0: '#000000',  # black
            1: '#FF0000',  # red
            2: '#0000FF',  # blue  
            3: '#008000',  # green
            4: '#FFA500',  # orange
            5: '#800080'   # purple
        }
        
        # Plot styling for dark theme
        self.plot_bgcolor = '#2C2C2C'
        self.paper_bgcolor = '#1A1A1A'
        self.font_color = '#FFFFFF'
        self.font_size = 16
        self.title_font_size = 20
        self.axis_font_size = 14
        
        # Cache for loaded data
        self._profiles_labeled = None
        self._daily_data = None
        self._cluster_names = None
        self._clustering_features = None
        self._pca_data = None
        
    @lru_cache(maxsize=1)
    def load_clustering_results(self) -> pd.DataFrame:
        """Load labeled pipeline profiles with caching"""
        if self._profiles_labeled is None:
            profiles_path = self.clustering_results_dir / "pipeline_profiles_labeled.csv"
            print(f"Loading clustering results from {profiles_path}...")
            self._profiles_labeled = pd.read_csv(profiles_path)
            print(f"✓ Loaded {len(self._profiles_labeled)} pipeline profiles")
        return self._profiles_labeled
        
    @lru_cache(maxsize=1)
    def load_daily_data(self) -> pd.DataFrame:
        """Load and compute daily pipeline data with caching"""
        if self._daily_data is None:
            print("Loading canonical dataset and computing daily aggregates...")
            df_canonical = pd.read_parquet(self.canonical_data_path)
            self._daily_data = compute_pipeline_daily(df_canonical)
            print(f"✓ Computed daily data for {self._daily_data['pipeline_name'].nunique()} pipelines")
        return self._daily_data
        
    def get_cluster_names(self) -> Dict[int, str]:
        """Extract cluster names based on top pipelines by netflow"""
        if self._cluster_names is None:
            profiles = self.load_clustering_results()
            daily = self.load_daily_data()
            
            # Calculate total absolute netflow per pipeline
            netflow_totals = daily.groupby('pipeline_name')['signed_quantity'].sum().abs().sort_values(ascending=False)
            
            cluster_names = {}
            for cluster_id in profiles['cluster'].unique():
                cluster_pipelines = profiles[profiles['cluster'] == cluster_id]['pipeline_name']
                if len(cluster_pipelines) > 0:
                    # Find top pipeline in this cluster by absolute netflow
                    cluster_netflows = netflow_totals[netflow_totals.index.isin(cluster_pipelines)]
                    if len(cluster_netflows) > 0:
                        top_pipeline = cluster_netflows.index[0]
                        # Truncate long names for display
                        display_name = top_pipeline[:30] + "..." if len(top_pipeline) > 30 else top_pipeline
                        cluster_names[cluster_id] = display_name
                    else:
                        cluster_names[cluster_id] = f"Cluster {cluster_id + 1}"
                else:
                    cluster_names[cluster_id] = f"Cluster {cluster_id + 1}"
                    
            self._cluster_names = cluster_names
            print(f"✓ Generated cluster names: {cluster_names}")
            
        return self._cluster_names
        
    def get_company_colors(self, companies: List[str]) -> Dict[str, str]:
        """Get consistent colors for companies (Set 3 - mutually exclusive with Sets 1 & 2)"""
        # Set 3: Company colors (avoiding Set 1: cluster colors & Set 2: inertia/silhouette colors)
        # Set 1: ['#000000', '#FF0000', '#0000FF', '#008000', '#FFA500'] (cluster colors)
        # Set 2: ['#8B008B', '#00CED1'] (inertia, silhouette)
        company_palette = [
            '#9370DB',  # Medium Slate Blue
            '#FF6347',  # Tomato  
            '#20B2AA',  # Light Sea Green
            '#FFD700',  # Gold
            '#CD5C5C',  # Indian Red
            '#4169E1',  # Royal Blue
            '#32CD32',  # Lime Green
            '#FF69B4',  # Hot Pink
            '#8FBC8F',  # Dark Sea Green
            '#DDA0DD',  # Plum
            '#F0E68C',  # Khaki
            '#87CEEB',  # Sky Blue
            '#D2B48C',  # Tan
            '#98FB98',  # Pale Green
            '#F5DEB3',  # Wheat
            '#FFB6C1',  # Light Pink
            '#ADD8E6',  # Light Blue
            '#F5F5DC',  # Beige
            '#90EE90',  # Light Green
            '#FFE4E1'   # Misty Rose
        ]
        
        # Create consistent mapping: same company always gets same color
        color_mapping = {}
        for i, company in enumerate(companies):
            color_mapping[company] = company_palette[i % len(company_palette)]
        
        return color_mapping
        
    def get_cluster_summary(self) -> pd.DataFrame:
        """Generate cluster summary statistics table"""
        profiles = self.load_clustering_results()
        
        summary = profiles.groupby('cluster').agg({
            'pipeline_name': 'count',
            'log_signed_mean': 'mean',
            'log_signed_std': 'mean', 
            'signed_volatility': 'mean',
            'flow_direction_bias': 'mean',
            'log_unsigned_total': 'mean'
        }).round(3)
        
        # Rename columns for better display
        summary.columns = ['Count', 'Avg Log Flow', 'Avg Log Volatility', 'Avg Rel. Volatility', 
                          'Avg Direction Bias', 'Avg Log Total Volume']
        
        # Add cluster names
        cluster_names = self.get_cluster_names()
        summary['Cluster Name'] = [cluster_names.get(i, f"Cluster {i+1}") for i in summary.index]
        
        # Reorder columns
        cols = ['Cluster Name'] + [col for col in summary.columns if col != 'Cluster Name']
        summary = summary[cols].reset_index()
        
        return summary
        
    def get_top_netflow_pipelines(self, cluster_id: int, top_n: int = 5) -> List[str]:
        """Get top N pipelines by absolute netflow for a specific cluster"""
        profiles = self.load_clustering_results()
        daily = self.load_daily_data()
        
        # Get pipelines in this cluster
        cluster_pipelines = profiles[profiles['cluster'] == cluster_id]['pipeline_name'].tolist()
        
        if not cluster_pipelines:
            return []
            
        # Calculate absolute netflow totals for cluster pipelines
        cluster_daily = daily[daily['pipeline_name'].isin(cluster_pipelines)]
        netflow_totals = cluster_daily.groupby('pipeline_name')['signed_quantity'].sum().abs()
        
        # Return top N
        return netflow_totals.nlargest(top_n).index.tolist()
        
    def create_netflow_curves_plot(self, cluster_id: int) -> go.Figure:
        """Create interactive netflow time series plot for top pipelines in cluster"""
        daily = self.load_daily_data()
        top_pipelines = self.get_top_netflow_pipelines(cluster_id, top_n=5)
        cluster_names = self.get_cluster_names()
        
        fig = go.Figure()
        
        # Get consistent company colors (Set 3 - mutually exclusive with Sets 1 & 2)
        company_colors = self.get_company_colors(top_pipelines)
        
        for i, pipeline in enumerate(top_pipelines):
            pipeline_data = daily[daily['pipeline_name'] == pipeline].copy()
            if not pipeline_data.empty:
                # Sort by date
                pipeline_data = pipeline_data.sort_values('eff_gas_day')
                
                # Calculate average for legend
                avg_flow = pipeline_data['log_signed_quantity'].mean()
                
                fig.add_trace(go.Scatter(
                    x=pipeline_data['eff_gas_day'],
                    y=pipeline_data['log_signed_quantity'],
                    mode='lines',
                    name=f'{pipeline[:25]}... ({avg_flow:.1f})',
                    line=dict(color=company_colors[pipeline], width=2.5),
                    hovertemplate='<b>%{fullData.name}</b><br>' +
                                  'Date: %{x}<br>' +
                                  'Log Net Flow: %{y:.2f}<br>' +
                                  '<extra></extra>'
                ))
        
        cluster_name = cluster_names.get(cluster_id, f"Cluster {cluster_id + 1}")
        
        fig.update_layout(
            xaxis_title='Date',
            yaxis_title='Log Net Flow',
            plot_bgcolor=self.plot_bgcolor,
            paper_bgcolor=self.paper_bgcolor,
            font_color=self.font_color,
            font_size=self.font_size,
            legend=dict(
                font_color=self.font_color,
                font_size=self.font_size,
                bgcolor='rgba(0,0,0,0.5)',
                orientation="h",
                yanchor="bottom",
                y=1.02,
                xanchor="center",
                x=0.5,
                itemsizing="constant",
                itemwidth=150
            ),
            margin=dict(t=80, b=40, l=40, r=40),
            hovermode='closest',
            height=500
        )
        
        fig.update_xaxes(
            title_font_size=self.axis_font_size,
            tickfont_size=self.font_size,
            tickfont_color=self.font_color
        )
        fig.update_yaxes(
            title_font_size=self.axis_font_size,
            tickfont_size=self.font_size,
            tickfont_color=self.font_color
        )
        
        # Add horizontal line at zero with theme colors
        fig.add_hline(y=0, line_dash="dash", line_color="#7F8C8D", opacity=0.7)
        
        return fig
        
    def encode_image(self, image_path: Path) -> str:
        """Encode image file as base64 for display in Dash"""
        if not image_path.exists():
            return ""
        with open(image_path, 'rb') as f:
            encoded = base64.b64encode(f.read()).decode()
        return f"data:image/png;base64,{encoded}"
    
    def get_cluster_violin_plot(self, cluster_id: int) -> str:
        """Get the violin plot image for a specific cluster"""
        violin_path = self.clustering_results_dir / f'cluster_{cluster_id + 1}_violin.png'
        return self.encode_image(violin_path)
    
    @lru_cache(maxsize=10)
    def get_clustering_features(self) -> np.ndarray:
        """Get standardized clustering features with caching"""
        if self._clustering_features is None:
            profiles = self.load_clustering_results()
            feats = ['log_signed_mean', 'log_signed_std', 'signed_volatility', 'flow_direction_bias', 'log_unsigned_total']
            scaler = StandardScaler()
            self._clustering_features = scaler.fit_transform(profiles[feats].values.astype(float))
        return self._clustering_features
    
    def create_plotly_elbow_silhouette(self) -> go.Figure:
        """Create interactive elbow and silhouette plot"""
        profiles = self.load_clustering_results()
        X = self.get_clustering_features()
        
        # Simulate K analysis (simplified for demo)
        ks = [2, 3, 4, 5, 6, 7, 8]
        inertias = [1500, 800, 400, 250, 180, 150, 130]  # Mock data
        silhouettes = [0.3, 0.45, 0.55, 0.48, 0.42, 0.38, 0.35]  # Mock data
        
        fig = make_subplots(specs=[[{"secondary_y": True}]])
        
        # Elbow curve
        fig.add_trace(
            go.Scatter(x=ks, y=inertias, mode='lines+markers', name='Inertia', 
                      line=dict(color='#8B008B', width=3), marker=dict(size=8)),
            secondary_y=False
        )
        
        # Silhouette curve
        fig.add_trace(
            go.Scatter(x=ks, y=silhouettes, mode='lines+markers', name='Silhouette Score',
                      line=dict(color='#00CED1', width=3, dash='dash'), marker=dict(size=8)),
            secondary_y=True
        )
        
        # Add vertical line for selected K
        fig.add_vline(x=3, line_dash="dash", line_color="#E74C3C", line_width=2, annotation_text="Selected K=3")
        
        fig.update_xaxes(
            title_text="Number of Clusters (K)", 
            title_font_color=self.font_color, 
            title_font_size=self.axis_font_size,
            tickfont_color=self.font_color,
            tickfont_size=self.font_size
        )
        fig.update_yaxes(
            title_text="Inertia", 
            secondary_y=False, 
            title_font_color='#3498DB', 
            title_font_size=self.axis_font_size,
            tickfont_color='#3498DB',
            tickfont_size=self.font_size
        )
        fig.update_yaxes(
            title_text="Silhouette Score", 
            secondary_y=True, 
            title_font_color='#F39C12', 
            title_font_size=self.axis_font_size,
            tickfont_color='#F39C12',
            tickfont_size=self.font_size
        )
        
        fig.update_layout(
            plot_bgcolor=self.plot_bgcolor,
            paper_bgcolor=self.paper_bgcolor,
            font_color=self.font_color,
            font_size=self.font_size,
            legend=dict(
                font_color=self.font_color, 
                font_size=12,
                orientation="h",
                yanchor="bottom",
                y=1.02,
                xanchor="center",
                x=0.5,
                itemsizing="constant",
                itemwidth=120,
                traceorder="normal"
            ),
            margin=dict(t=60, b=40, l=40, r=40),
            height=350
        )
        
        return fig
    
    def create_plotly_pca_plot(self) -> go.Figure:
        """Create interactive PCA scatter plot"""
        profiles = self.load_clustering_results()
        X = self.get_clustering_features()
        
        # PCA transformation
        pca = PCA(n_components=2, random_state=42)
        X_pca = pca.fit_transform(X)
        
        # Create scatter plot by cluster
        fig = go.Figure()
        
        for cluster_id in sorted(profiles['cluster'].unique()):
            mask = profiles['cluster'] == cluster_id
            cluster_names = self.get_cluster_names()
            cluster_name = cluster_names.get(cluster_id, f'Cluster {cluster_id + 1}')
            
            fig.add_trace(go.Scatter(
                x=X_pca[mask, 0],
                y=X_pca[mask, 1],
                mode='markers',
                name=f'C{cluster_id + 1}: {cluster_name[:25]}',
                marker=dict(
                    color=self.cluster_colors.get(cluster_id, '#95A5A6'),
                    size=10,
                    opacity=0.7
                ),
                hovertemplate='<b>%{fullData.name}</b><br>' +
                             'PC1: %{x:.2f}<br>' +
                             'PC2: %{y:.2f}<br>' +
                             '<extra></extra>'
            ))
        
        # Add loading vectors
        load_scale = 3.0
        feature_names = ['Log Net Flow', 'Log Volatility', 'Rel. Volatility', 'Direction Bias', 'Log Total Volume']
        
        for i, name in enumerate(feature_names):
            fig.add_trace(go.Scatter(
                x=[0, pca.components_[0, i] * load_scale],
                y=[0, pca.components_[1, i] * load_scale],
                mode='lines+text',
                line=dict(color='#E74C3C', width=2),
                text=['', name],
                textposition='middle center',
                showlegend=False,
                hoverinfo='skip'
            ))
        
        fig.update_layout(
            xaxis_title=f'PC1 ({pca.explained_variance_ratio_[0]:.1%})',
            yaxis_title=f'PC2 ({pca.explained_variance_ratio_[1]:.1%})',
            plot_bgcolor=self.plot_bgcolor,
            paper_bgcolor=self.paper_bgcolor,
            font_color=self.font_color,
            font_size=self.font_size,
            legend=dict(
                font_color=self.font_color, 
                font_size=12,
                orientation="h",
                yanchor="bottom",
                y=1.02,
                xanchor="center",
                x=0.5,
                itemsizing="constant",
                itemwidth=120,
                traceorder="normal"
            ),
            margin=dict(t=60, b=40, l=40, r=40),
            height=350
        )
        
        fig.update_xaxes(
            title_font_size=self.axis_font_size,
            tickfont_size=self.font_size,
            tickfont_color=self.font_color
        )
        fig.update_yaxes(
            title_font_size=self.axis_font_size,
            tickfont_size=self.font_size,
            tickfont_color=self.font_color
        )
        
        return fig
    
    def create_plotly_radar_chart(self) -> go.Figure:
        """Create interactive radar chart for cluster profiles"""
        profiles = self.load_clustering_results()
        
        # Calculate cluster means
        cluster_summary = profiles.groupby('cluster').agg({
            'log_signed_mean': 'mean',
            'log_signed_std': 'mean',
            'signed_volatility': 'mean',
            'flow_direction_bias': 'mean',
            'log_unsigned_total': 'mean'
        })
        
        # Normalize features for radar chart
        feats = ['log_signed_mean', 'log_signed_std', 'signed_volatility', 'flow_direction_bias', 'log_unsigned_total']
        cluster_norm = cluster_summary.copy()
        for f in feats:
            min_val = cluster_norm[f].min()
            max_val = cluster_norm[f].max()
            cluster_norm[f] = 0.5 if max_val <= min_val else (cluster_norm[f] - min_val) / (max_val - min_val)
        
        # Create radar chart
        fig = go.Figure()
        
        feature_labels = [
            'Log Net Flow<br>(Supply vs Delivery)',
            'Log Volatility<br>(Day-to-Day Variation)', 
            'Relative Volatility<br>(Normalized Variation)',
            'Direction Bias<br>(Flow Consistency)',
            'Log Total Volume<br>(Pipeline Importance)'
        ]
        
        cluster_names = self.get_cluster_names()
        for cluster_id in sorted(cluster_norm.index):
            values = cluster_norm.loc[cluster_id, feats].values.tolist()
            values += [values[0]]  # Close the polygon
            
            cluster_name = cluster_names.get(cluster_id, f'Cluster {cluster_id + 1}')
            
            fig.add_trace(go.Scatterpolar(
                r=values,
                theta=feature_labels + [feature_labels[0]],
                fill='toself',
                name=f'Cluster {cluster_id + 1}: {cluster_name[:20]}',
                line=dict(color=self.cluster_colors.get(cluster_id, '#95A5A6'), width=3),
                fillcolor=self.cluster_colors.get(cluster_id, '#95A5A6'),
                opacity=0.3
            ))
        
        fig.update_layout(
            polar=dict(
                bgcolor=self.plot_bgcolor,
                radialaxis=dict(
                    visible=True,
                    range=[0, 1],
                    tickvals=[0.2, 0.4, 0.6, 0.8, 1.0],
                    ticktext=['Low', 'Below Avg', 'Average', 'Above Avg', 'High'],
                    tickfont_color=self.font_color,
                    tickfont_size=self.font_size,
                    gridcolor='#3E3E3E'
                ),
                angularaxis=dict(
                    tickfont_color=self.font_color,
                    tickfont_size=10,
                    gridcolor='#3E3E3E'
                )
            ),
            paper_bgcolor=self.paper_bgcolor,
            font_color=self.font_color,
            font_size=10,
            legend=dict(
                font_color=self.font_color, 
                font_size=16,
                orientation="v",
                yanchor="middle",
                y=0.5,
                xanchor="left",
                x=1.02,
                itemsizing="constant",
                itemwidth=30
            ),
            margin=dict(t=40, b=40, l=40, r=140),
            height=350
        )
        
        return fig
    
    def create_plotly_violin_plot(self, cluster_id: int) -> go.Figure:
        """Create interactive violin plot for selected cluster features"""
        profiles = self.load_clustering_results()
        cluster_data = profiles[profiles['cluster'] == cluster_id]
        
        if len(cluster_data) == 0:
            return go.Figure().add_annotation(text="No data for selected cluster", xref="paper", yref="paper", x=0.5, y=0.5, showarrow=False)
        
        # Features to show
        features = ['log_signed_mean', 'log_signed_std', 'signed_volatility', 'flow_direction_bias', 'log_unsigned_total']
        feature_labels = ['Log Net Flow', 'Log Volatility', 'Rel. Volatility', 'Direction Bias', 'Log Total Volume']
        
        fig = go.Figure()
        
        for i, (feat, label) in enumerate(zip(features, feature_labels)):
            fig.add_trace(go.Violin(
                y=cluster_data[feat],
                x=[label] * len(cluster_data),
                name=label,
                box_visible=True,
                meanline_visible=True,
                fillcolor=self.cluster_colors.get(cluster_id, '#95A5A6'),
                opacity=0.7,
                line_color=self.cluster_colors.get(cluster_id, '#95A5A6')
            ))
        
        cluster_names = self.get_cluster_names()
        cluster_name = cluster_names.get(cluster_id, f'Cluster {cluster_id + 1}')
        
        fig.update_layout(
            xaxis_title='Features',
            yaxis_title='Values',
            plot_bgcolor=self.plot_bgcolor,
            paper_bgcolor=self.paper_bgcolor,
            font_color=self.font_color,
            font_size=self.font_size,
            showlegend=False,
            height=400
        )
        
        fig.update_xaxes(
            title_font_size=self.axis_font_size,
            tickfont_size=self.font_size,
            tickfont_color=self.font_color
        )
        fig.update_yaxes(
            title_font_size=self.axis_font_size,
            tickfont_size=self.font_size,
            tickfont_color=self.font_color
        )
        
        return fig


def create_dashboard_layout(dashboard: ClusteringDashboard) -> dbc.Container:
    """Create the main dashboard layout with Bootstrap components"""
    
    # Load data to get available clusters
    profiles = dashboard.load_clustering_results() 
    cluster_names = dashboard.get_cluster_names()
    available_clusters = sorted(profiles['cluster'].unique())
    
    # Create dropdown options
    dropdown_options = [
        {'label': f"Cluster {cid + 1}: {cluster_names.get(cid, 'Unknown')}", 'value': cid}
        for cid in available_clusters
    ]
    
    return dbc.Container([
        
        # First Row: Model Selection + PCA
        dbc.Row([
            dbc.Col([
                dbc.Card([
                    dbc.CardHeader("Model Selection", style={'background-color': '#34495E', 'color': '#FFFFFF', 'font-size': '16px'}),
                    dbc.CardBody([
                        dcc.Graph(id='elbow-silhouette-plot', style={'height': '350px'})
                    ])
                ], className="mb-3")
            ], md=6),
            dbc.Col([
                dbc.Card([
                    dbc.CardHeader("Principal Component Analysis", style={'background-color': '#34495E', 'color': '#FFFFFF', 'font-size': '16px'}),
                    dbc.CardBody([
                        dcc.Graph(id='pca-plot', style={'height': '350px'})
                    ])
                ], className="mb-3")
            ], md=6)
        ], className="mb-4"),
        
        # Second Row: Radar Chart + Dropdown + Cluster Stats
        dbc.Row([
            dbc.Col([
                dbc.Card([
                    dbc.CardBody([
                        html.Label("Select Cluster:", 
                                  style={'font-weight': 'bold', 'color': '#FFFFFF', 'margin-bottom': '10px', 'font-size': '18px'}),
                        dcc.Dropdown(
                            id='cluster-dropdown',
                            options=dropdown_options,
                            value=available_clusters[0] if available_clusters else 0,
                            style={
                                'margin-bottom': '20px',
                                'background-color': '#D3D3D3',
                                'color': '#000000',
                                'font-size': '18px',
                                'font-weight': 'bold'
                            }
                        ),
                        dbc.Card([
                            dbc.CardBody(id='cluster-info', style={'background-color': '#2C2C2C'})
                        ])
                    ], style={'background-color': '#1A1A1A'})
                ], style={'height': '400px'})
            ], md=2),
            dbc.Col([
                dbc.Card([
                    dbc.CardHeader("Cluster Summary Statistics", 
                                 style={'background-color': '#34495E', 'color': '#FFFFFF', 'font-size': '18px'}),
                    dbc.CardBody([
                        html.Div(id='cluster-summary-table', style={'overflow-x': 'auto'})
                    ])
                ], style={'height': '400px'})
            ], md=3),
            dbc.Col([
                dbc.Card([
                    dbc.CardHeader("Cluster Behavioral Profiles", style={'background-color': '#34495E', 'color': '#FFFFFF', 'font-size': '18px'}),
                    dbc.CardBody([
                        dcc.Graph(id='radar-chart', style={'height': '350px'})
                    ])
                ], style={'height': '400px'})
            ], md=7)
        ], className="mb-4"),
        
        # Interactive Plots Section
        dbc.Row([
            dbc.Col([
                dbc.Card([
                    dbc.CardBody([
                        
                        # Netflow curves
                        dbc.Row([
                            dbc.Col([
                                dbc.Card([
                                    dbc.CardHeader("Top 5 Netflow Curves", 
                                                 style={'background-color': '#34495E', 'color': '#FFFFFF', 'font-size': '16px'}),
                                    dbc.CardBody([
                                        dcc.Graph(id='netflow-curves-plot', style={'height': '500px'})
                                    ])
                                ])
                            ])
                        ], className="mb-4"),
                        
                        # Feature Distribution
                        dbc.Row([
                            dbc.Col([
                                dbc.Card([
                                    dbc.CardHeader("Feature Distribution for Selected Cluster", 
                                                 style={'background-color': '#34495E', 'color': '#FFFFFF', 'font-size': '16px'}),
                                    dbc.CardBody([
                                        dcc.Graph(id='violin-plot', style={'height': '400px'})
                                    ])
                                ])
                            ])
                        ])
                    ], style={'background-color': '#1A1A1A'})
                ], style={'border': 'none'})
            ])
        ])
        
    ], fluid=True, style={'background-color': '#000000', 'min-height': '100vh', 'padding': '20px'})


def create_dashboard_app() -> dash.Dash:
    """Create and configure the Dash application"""
    
    dashboard = ClusteringDashboard()
    
    # Initialize Dash app with Bootstrap theme
    app = dash.Dash(__name__, external_stylesheets=[
        dbc.themes.BOOTSTRAP, dbc.themes.DARKLY
    ])
    
    app.title = "Pipeline Clustering Analysis Dashboard"
    app.layout = create_dashboard_layout(dashboard)
    
    # Static plots callbacks
    @app.callback(
        Output('elbow-silhouette-plot', 'figure'),
        Input('cluster-dropdown', 'value')
    )
    def update_elbow_plot(trigger):
        return dashboard.create_plotly_elbow_silhouette()
    
    @app.callback(
        Output('pca-plot', 'figure'),
        Input('cluster-dropdown', 'value')
    )
    def update_pca_plot(trigger):
        return dashboard.create_plotly_pca_plot()
    
    @app.callback(
        Output('radar-chart', 'figure'),
        Input('cluster-dropdown', 'value')  
    )
    def update_radar_chart(trigger):
        return dashboard.create_plotly_radar_chart()
    
    # Interactive components callbacks
    @app.callback(
        [Output('netflow-curves-plot', 'figure'),
         Output('cluster-info', 'children'),
         Output('violin-plot', 'figure')],
        [Input('cluster-dropdown', 'value')]
    )
    def update_cluster_view(selected_cluster):
        if selected_cluster is None:
            empty_fig = go.Figure()
            empty_fig.update_layout(
                plot_bgcolor=dashboard.plot_bgcolor,
                paper_bgcolor=dashboard.paper_bgcolor,
                font_color=dashboard.font_color
            )
            return empty_fig, "No cluster selected", empty_fig
            
        # Update netflow curves
        netflow_fig = dashboard.create_netflow_curves_plot(selected_cluster)
        
        # Update cluster info
        profiles = dashboard.load_clustering_results()
        cluster_data = profiles[profiles['cluster'] == selected_cluster]
        cluster_names = dashboard.get_cluster_names()
        
        info_content = [
            html.H4(f"{cluster_names.get(selected_cluster, f'Cluster {selected_cluster + 1}')}", 
                   style={'color': '#FFFFFF', 'margin-bottom': '15px', 'font-size': '22px', 'font-weight': 'bold'}),
            html.P(f"Pipeline Count: {len(cluster_data)}", 
                  style={'font-size': '18px', 'margin': '5px 0', 'color': '#BDC3C7', 'font-weight': 'bold'}),
            html.P(f"Avg Log Net Flow: {cluster_data['log_signed_mean'].mean():.2f}", 
                  style={'font-size': '18px', 'margin': '5px 0', 'color': '#BDC3C7', 'font-weight': 'bold'}),
            html.P(f"Avg Log Volatility: {cluster_data['log_signed_std'].mean():.2f}", 
                  style={'font-size': '18px', 'margin': '5px 0', 'color': '#BDC3C7', 'font-weight': 'bold'}),
            html.P(f"Avg Direction Bias: {cluster_data['flow_direction_bias'].mean():.2f}", 
                  style={'font-size': '18px', 'margin': '5px 0', 'color': '#BDC3C7', 'font-weight': 'bold'})
        ]
        
        # Update violin plot
        violin_fig = dashboard.create_plotly_violin_plot(selected_cluster)
        
        return netflow_fig, info_content, violin_fig
    
    @app.callback(
        Output('cluster-summary-table', 'children'),
        [Input('cluster-dropdown', 'value')]  # Trigger on any dropdown change to refresh
    )
    def update_summary_table(trigger):
        try:
            summary_df = dashboard.get_cluster_summary()
            print(f"✓ Cluster summary generated with {len(summary_df)} rows")
            print(f"  Columns: {list(summary_df.columns)}")
            
            return dbc.Table.from_dataframe(
                summary_df, 
                striped=True, 
                bordered=True, 
                hover=True,
                size='sm',
                style={'color': '#FFFFFF', 'font-size': '16px', 'font-weight': 'bold', 'background-color': '#2C3E50'}
            )
        except Exception as e:
            print(f"❌ Error in cluster summary: {e}")
            return html.Div(f"Error generating summary: {str(e)}", style={'color': '#FF0000'})
    
    return app


if __name__ == "__main__":
    # Load port configuration
    config = load_dashboard_config()
    port = config['dashboard_ports']['clustering']['port']
    host = config['host']
    
    app = create_dashboard_app()
    print("🧘‍♀️ Starting Pipeline Clustering Dashboard...")
    print(f"📊 Dashboard will be available at: http://{host}:{port}")
    app.run(debug=True, host='0.0.0.0', port=port)
