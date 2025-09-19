#!/usr/bin/env python3
"""
Simple Dash app for trend analysis visualization.
"""
import dash
from dash import dcc, html, Input, Output, callback
import plotly.graph_objects as go
import plotly.express as px
import pandas as pd
from pathlib import Path
import sys
from datetime import datetime, timedelta

# Add project root to path
project_root = Path(__file__).parent.parent.parent
sys.path.insert(0, str(project_root))

from utils.paths import get_repo_root

class TrendDashApp:
    def __init__(self):
        """Initialize the Trend Analysis Dashboard application."""
        self.app = dash.Dash(__name__)
        self.results_dir = Path(get_repo_root()) / "results" / "trend_analysis"
        
        # Simple name abbreviations
        self.name_abbreviations = {
            'anr pipeline company': 'ANR',
            'columbia gas transmission llc': 'CGT, LLC',
            'columbia gulf transmission company': 'CGTC',
            'dominion transmission inc': 'DTI',
            'el paso natural gas company': 'EPNG',
            'equitrans lp': 'EQT, LP',
            'florida gas transmission company llc': 'FGT, LLC',
            'gulf south pipeline company lp': 'GSP, LP',
            'natural gas pipeline company of america llc': 'NGPL, LLC',
            'northern natural gas company': 'NNG',
            'northwest pipeline gp': 'NWP, GP',
            'pacific gas and electric company': 'PG&E',
            'questar overthrust pipeline company': 'QOPC',
            'rockies express pipeline llc': 'REX, LLC',
            'rover pipeline': 'ROVER',
            'southern california gas company': 'SoCal Gas',
            'tennessee gas pipeline company': 'TGPC',
            'texas eastern transmission lp': 'TET, LP',
            'texas gas transmission llc': 'TGT, LLC',
            'transcontinental gas pipe line company llc': 'Transco, LLC'
        }
        
        self.data_cache = {}
        self.setup_layout()
        self.setup_callbacks()
    
    def load_company_data(self, directory_name):
        """Load data for a specific company."""
        if directory_name in self.data_cache:
            return self.data_cache[directory_name]
        
        daily_file = self.results_dir / "individual_pipelines" / directory_name / "daily_data.csv"
        
        if not daily_file.exists():
            return None
        
        try:
            df = pd.read_csv(daily_file)
            df['date'] = pd.to_datetime(df['date'])
            df = df.sort_values('date')
            
            # Cache the data
            self.data_cache[directory_name] = df
            return df
        except Exception as e:
            print(f"Error loading {directory_name}: {e}")
            return None
    
    def get_available_companies(self):
        """Get list of available companies."""
        individual_dir = self.results_dir / "individual_pipelines"
        
        if not individual_dir.exists():
            return []
        
        companies = []
        for dir_path in individual_dir.iterdir():
            if dir_path.is_dir():
                dir_name = dir_path.name
                daily_file = dir_path / "daily_data.csv"
                
                if daily_file.exists():
                    abbrev = self.name_abbreviations.get(dir_name, dir_name.upper()[:8])
                    companies.append({'label': abbrev, 'value': dir_name})
        
        return sorted(companies, key=lambda x: x['label'])
    
    def setup_layout(self):
        """Setup the Dash app layout."""
        companies = self.get_available_companies()
        
        self.app.layout = html.Div([
            html.H1("Natural Gas Pipeline Trend Analysis", 
                   style={
                       'textAlign': 'center', 
                       'marginBottom': 40,
                       'color': 'white',
                       'fontSize': '32px',
                       'fontWeight': 'bold'
                   }),
            
            html.Div([
                html.Div([
                    html.Label("Select Company:", 
                             style={
                                 'fontWeight': 'bold',
                                 'color': 'white',
                                 'fontSize': '28px',
                                 'marginBottom': '15px'
                             }),
                    dcc.Dropdown(
                        id='company-dropdown',
                        options=companies,
                        value=companies[0]['value'] if companies else None,
                        style={
                            'width': '100%',
                            'fontSize': '24px'
                        }
                    )
                ], style={'width': '48%', 'display': 'inline-block'}),
                
                html.Div([
                    html.Label("Analysis Type:", 
                             style={
                                 'fontWeight': 'bold',
                                 'color': 'white',
                                 'fontSize': '28px',
                                 'marginBottom': '15px'
                             }),
                    dcc.Dropdown(
                        id='analysis-dropdown',
                        options=[
                            {'label': 'Net Flow Trend', 'value': 'netflow'},
                            {'label': 'Absolute Flow Trend', 'value': 'absolute'},
                            {'label': 'Transaction Count', 'value': 'transactions'},
                            {'label': 'Moving Averages (7d, 30d)', 'value': 'moving_avg'},
                            {'label': 'Volatility Analysis', 'value': 'volatility'},
                            {'label': 'Monthly Aggregation', 'value': 'monthly'}
                        ],
                        value='netflow',
                        style={
                            'width': '100%',
                            'fontSize': '24px'
                        }
                    )
                ], style={'width': '48%', 'float': 'right', 'display': 'inline-block'})
            ], style={'marginBottom': 40}),
            
            dcc.Graph(id='main-chart'),
            
            html.Div(id='company-stats', style={'marginTop': 30}),
            
            html.Div(id='analysis-explanation', style={'marginTop': 30})
            
        ], style={
            'margin': '20px',
            'backgroundColor': 'black',
            'minHeight': '100vh',
            'padding': '20px'
        })
    
    def setup_callbacks(self):
        """Setup Dash callbacks."""
        
        @self.app.callback(
            [Output('main-chart', 'figure'),
             Output('company-stats', 'children'),
             Output('analysis-explanation', 'children')],
            [Input('company-dropdown', 'value'),
             Input('analysis-dropdown', 'value')]
        )
        def update_chart(selected_company, analysis_type):
            if not selected_company or not analysis_type:
                return {}, "", ""
            
            # Load company data
            df = self.load_company_data(selected_company)
            if df is None or len(df) == 0:
                return {}, "No data available", ""
            
            # Get company abbreviation for title
            company_name = self.name_abbreviations.get(selected_company, selected_company)
            
            # Create figure based on analysis type
            fig = go.Figure()
            
            if analysis_type == 'netflow':
                fig.add_trace(go.Scatter(
                    x=df['date'],
                    y=df['netflow'] / 1e6,
                    mode='lines',
                    name='Net Flow',
                    line=dict(color='blue', width=2)
                ))
                fig.update_layout(
                    title=f"{company_name} - Net Flow Trend",
                    xaxis_title="Date",
                    yaxis_title="Net Flow (Million Units)"
                )
                
            elif analysis_type == 'absolute':
                fig.add_trace(go.Scatter(
                    x=df['date'],
                    y=df['absolute_flow'] / 1e6,
                    mode='lines',
                    name='Absolute Flow',
                    line=dict(color='green', width=2)
                ))
                fig.update_layout(
                    title=f"{company_name} - Absolute Flow Trend",
                    xaxis_title="Date",
                    yaxis_title="Absolute Flow (Million Units)"
                )
                
            elif analysis_type == 'transactions':
                fig.add_trace(go.Scatter(
                    x=df['date'],
                    y=df['transaction_count'],
                    mode='lines',
                    name='Transactions',
                    line=dict(color='red', width=2)
                ))
                fig.update_layout(
                    title=f"{company_name} - Transaction Count",
                    xaxis_title="Date",
                    yaxis_title="Number of Transactions"
                )
                
            elif analysis_type == 'moving_avg':
                # 7-day moving average
                df['ma_7'] = df['netflow'].rolling(window=7).mean()
                # 30-day moving average
                df['ma_30'] = df['netflow'].rolling(window=30).mean()
                
                fig.add_trace(go.Scatter(
                    x=df['date'],
                    y=df['netflow'] / 1e6,
                    mode='lines',
                    name='Net Flow',
                    line=dict(color='lightgray', width=1),
                    opacity=0.5
                ))
                fig.add_trace(go.Scatter(
                    x=df['date'],
                    y=df['ma_7'] / 1e6,
                    mode='lines',
                    name='7-day MA',
                    line=dict(color='blue', width=2)
                ))
                fig.add_trace(go.Scatter(
                    x=df['date'],
                    y=df['ma_30'] / 1e6,
                    mode='lines',
                    name='30-day MA',
                    line=dict(color='red', width=2)
                ))
                fig.update_layout(
                    title=f"{company_name} - Moving Averages",
                    xaxis_title="Date",
                    yaxis_title="Net Flow (Million Units)"
                )
                
            elif analysis_type == 'volatility':
                # 30-day rolling standard deviation
                df['volatility'] = df['netflow'].rolling(window=30).std()
                
                fig.add_trace(go.Scatter(
                    x=df['date'],
                    y=df['volatility'] / 1e6,
                    mode='lines',
                    name='Volatility (30d)',
                    line=dict(color='purple', width=2),
                    fill='tonexty'
                ))
                fig.update_layout(
                    title=f"{company_name} - Volatility Analysis",
                    xaxis_title="Date",
                    yaxis_title="Volatility (Million Units)"
                )
                
            elif analysis_type == 'monthly':
                # Monthly aggregation
                df_monthly = df.groupby(df['date'].dt.to_period('M')).agg({
                    'netflow': 'sum',
                    'absolute_flow': 'sum',
                    'transaction_count': 'sum'
                }).reset_index()
                df_monthly['date'] = df_monthly['date'].dt.to_timestamp()
                
                fig.add_trace(go.Bar(
                    x=df_monthly['date'],
                    y=df_monthly['netflow'] / 1e6,
                    name='Monthly Net Flow',
                    marker_color='blue'
                ))
                fig.update_layout(
                    title=f"{company_name} - Monthly Aggregation",
                    xaxis_title="Month",
                    yaxis_title="Net Flow (Million Units)"
                )
            
            # Update layout styling
            fig.update_layout(
                height=600,
                margin=dict(l=60, r=60, t=100, b=60),
                paper_bgcolor='lightgray',
                plot_bgcolor='lightgray',
                showlegend=True,
                font=dict(size=18, color='black'),
                title_font=dict(size=28, color='black', family='Arial Black'),
                legend=dict(font=dict(size=16, color='black')),
            )
            
            # Update axis labels and tick fonts
            fig.update_xaxes(
                title_font=dict(size=22, color='black', family='Arial'),
                tickfont=dict(size=16, color='black')
            )
            fig.update_yaxes(
                title_font=dict(size=22, color='black', family='Arial'),
                tickfont=dict(size=16, color='black')
            )
            
            # Create stats
            total_volume = df['absolute_flow'].sum() / 1e9
            avg_daily = df['absolute_flow'].mean() / 1e6
            data_points = len(df)
            date_range = f"{df['date'].min().strftime('%Y-%m-%d')} to {df['date'].max().strftime('%Y-%m-%d')}"
            
            stats = html.Div([
                html.H3("Company Statistics", 
                       style={
                           'marginBottom': 20,
                           'color': 'white',
                           'fontSize': '28px',
                           'fontWeight': 'bold'
                       }),
                html.P(f"Total Volume: {total_volume:.1f}B units",
                      style={'color': 'white', 'fontSize': '28px', 'margin': '12px 0', 'fontWeight': 'bold'}),
                html.P(f"Average Daily Flow: {avg_daily:.1f}M units",
                      style={'color': 'white', 'fontSize': '28px', 'margin': '12px 0', 'fontWeight': 'bold'}),
                html.P(f"Data Points: {data_points:,} records",
                      style={'color': 'white', 'fontSize': '28px', 'margin': '12px 0', 'fontWeight': 'bold'}),
                html.P(f"Date Range: {date_range}",
                      style={'color': 'white', 'fontSize': '28px', 'margin': '12px 0', 'fontWeight': 'bold'})
            ], style={
                'backgroundColor': '#333333', 
                'padding': '20px', 
                'borderRadius': '8px',
                'border': '2px solid #555555'
            })
            
            # Create explanation based on analysis type
            explanations = {
                'netflow': {
                    'title': 'Net Flow Trend Analysis',
                    'text': 'Net flow represents the difference between inflow and outflow of gas through the pipeline. Positive values indicate more gas flowing in than out (storage/distribution), while negative values indicate more gas flowing out than in (withdrawal/supply). This metric helps identify operational patterns, seasonal demand variations, and pipeline utilization efficiency.'
                },
                'absolute': {
                    'title': 'Absolute Flow Trend Analysis',
                    'text': 'Absolute flow measures the total volume of gas moving through the pipeline regardless of direction. This metric provides insights into overall pipeline activity and throughput capacity. Higher absolute flows indicate busy periods or high demand, while lower flows may indicate maintenance periods, reduced demand, or operational constraints.'
                },
                'transactions': {
                    'title': 'Transaction Count Analysis',
                    'text': 'Transaction count represents the number of individual gas flow operations or transfers recorded per day. A higher transaction count typically indicates more active trading, multiple delivery points, or frequent operational adjustments. This metric helps understand operational complexity and market activity levels.'
                },
                'moving_avg': {
                    'title': 'Moving Averages Analysis',
                    'text': 'Moving averages smooth out short-term fluctuations to reveal underlying trends. The 7-day moving average shows weekly patterns and removes daily noise, while the 30-day moving average reveals monthly trends and seasonal patterns. Crossovers between short and long-term averages can indicate trend changes and operational shifts.'
                },
                'volatility': {
                    'title': 'Volatility Analysis',
                    'text': 'Volatility measures the degree of variation in gas flow over time using a 30-day rolling standard deviation. High volatility periods indicate unpredictable or highly variable flow patterns, often due to market disruptions, seasonal changes, or operational issues. Low volatility suggests stable, predictable operations.'
                },
                'monthly': {
                    'title': 'Monthly Aggregation Analysis',
                    'text': 'Monthly aggregation consolidates daily flows into monthly totals, revealing long-term seasonal patterns and annual trends. This view helps identify peak demand seasons (typically winter), maintenance periods, and year-over-year growth patterns. Useful for capacity planning and seasonal operational strategies.'
                }
            }
            
            explanation_info = explanations.get(analysis_type, {'title': '', 'text': ''})
            
            explanation = html.Div([
                html.H3(explanation_info['title'],
                       style={
                           'color': 'white',
                           'fontSize': '30px',
                           'fontWeight': 'bold',
                           'marginBottom': 25
                       }),
                html.P(explanation_info['text'],
                      style={
                          'color': 'lightgray',
                          'fontSize': '26px',
                          'lineHeight': '1.8',
                          'textAlign': 'justify',
                          'maxWidth': '100%',
                          'wordWrap': 'break-word'
                      })
            ], style={
                'backgroundColor': '#1a1a1a',
                'padding': '30px',
                'borderRadius': '8px',
                'border': '1px solid #444444',
                'marginTop': '20px'
            })
            
            return fig, stats, explanation
    
    def run_server(self, debug=False, port=None):
        """Run the Dash server."""
        if port is None:
            # Get port from centralized config
            from utils.dashboard_ports import get_dashboard_port
            port = get_dashboard_port('trend_analysis')
        self.app.run(debug=debug, port=port, host='0.0.0.0')


def main():
    """Main function to launch the Trend Analysis Dashboard."""
    from utils.dashboard_ports import get_dashboard_port, get_dashboard_host
    port = get_dashboard_port('trend_analysis')
    host = get_dashboard_host()
    
    app = TrendDashApp()
    print("🚀 Starting Dash app...")
    print(f"📊 Navigate to: http://{host}:{port}")
    app.run_server(debug=False)


if __name__ == '__main__':
    main()
