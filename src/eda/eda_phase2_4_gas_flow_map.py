#!/usr/bin/env python3
"""
Natural Gas State Flow Mapping
Creates interactive maps showing gas deliveries and flow patterns by state
"""

from __future__ import annotations

import pandas as pd
import numpy as np
import folium
import plotly.express as px
import plotly.graph_objects as go
from plotly.offline import plot
import json
import requests
from urllib.request import urlopen
from pathlib import Path
from loguru import logger
from typing import Dict, Any, Tuple

from src.utils.paths import eda_output_dir, results_dir


def load_state_data() -> pd.DataFrame:
    """Load and prepare state delivery data.
    
    Returns:
        pd.DataFrame: Merged state data with flow information and enhanced metadata
    """
    logger.info("Gas flow map | input=phase2-2/state_analysis.csv + phase2-3/state_flow_analysis.csv | purpose=load and merge state flow data for mapping")
    
    # Load state analysis data using centralized paths
    state_df = pd.read_csv(eda_output_dir("phase2-2") / "state_analysis.csv")
    flow_df = pd.read_csv(eda_output_dir("phase2-3") / "state_flow_analysis.csv")
    
    logger.info("Loaded state analysis: {} rows, flow analysis: {} rows", len(state_df), len(flow_df))
    
    # Merge the datasets
    merged_df = pd.merge(state_df, flow_df[['state_abb', 'net_flow']], on='state_abb', how='left')
    
    # Add full state names for mapping
    state_names = {
        'AL': 'Alabama', 'AZ': 'Arizona', 'AR': 'Arkansas', 'CA': 'California',
        'CO': 'Colorado', 'CT': 'Connecticut', 'DE': 'Delaware', 'DC': 'District of Columbia',
        'FL': 'Florida', 'GA': 'Georgia', 'ID': 'Idaho', 'IL': 'Illinois',
        'IN': 'Indiana', 'IA': 'Iowa', 'KS': 'Kansas', 'KY': 'Kentucky',
        'LA': 'Louisiana', 'ME': 'Maine', 'MD': 'Maryland', 'MA': 'Massachusetts',
        'MI': 'Michigan', 'MN': 'Minnesota', 'MS': 'Mississippi', 'MO': 'Missouri',
        'MT': 'Montana', 'NE': 'Nebraska', 'NV': 'Nevada', 'NH': 'New Hampshire',
        'NJ': 'New Jersey', 'NM': 'New Mexico', 'NY': 'New York', 'NC': 'North Carolina',
        'ND': 'North Dakota', 'OH': 'Ohio', 'OK': 'Oklahoma', 'OR': 'Oregon',
        'PA': 'Pennsylvania', 'RI': 'Rhode Island', 'SC': 'South Carolina', 'SD': 'South Dakota',
        'TN': 'Tennessee', 'TX': 'Texas', 'UT': 'Utah', 'VT': 'Vermont',
        'VA': 'Virginia', 'WA': 'Washington', 'WV': 'West Virginia', 'WI': 'Wisconsin',
        'WY': 'Wyoming'
    }
    
    merged_df['state_name'] = merged_df['state_abb'].map(state_names)
    
    # Convert volumes to billions for readability
    merged_df['total_volume_billions'] = merged_df['total_volume'] / 1e9
    
    # Classify states by flow type
    def classify_flow_type(row):
        if row['receipt_ratio'] >= 60:
            return 'Major Producer'
        elif row['receipt_ratio'] >= 40:
            return 'Balanced/Minor Producer'
        elif row['receipt_ratio'] >= 25:
            return 'Balanced'
        else:
            return 'Major Consumer'
    
    merged_df['flow_type'] = merged_df.apply(classify_flow_type, axis=1)
    
    logger.info("Gas flow map | output=merged_state_data | rows={} states with flow classifications", len(merged_df))
    return merged_df


def create_folium_map(df: pd.DataFrame) -> folium.Map:
    """Create interactive Folium map with state choropleth.
    
    Args:
        df: DataFrame with state flow data and classifications
        
    Returns:
        folium.Map: Interactive map with state markers and flow direction indicators
    """
    logger.info("Gas flow map | input=state_flow_data | purpose=create interactive Folium choropleth map with flow direction markers")
    
    # Get US states geojson
    us_states_url = 'https://raw.githubusercontent.com/PublicaMundi/MappingAPI/master/data/geojson/us-states.json'
    
    try:
        with urlopen(us_states_url) as response:
            us_states = json.load(response)
    except:
        print("⚠️ Could not load US states geojson, creating basic map...")
        # Create a basic map centered on US
        m = folium.Map(location=[39.8283, -98.5795], zoom_start=4)
        
        # Add markers for top states
        top_states = df.nlargest(10, 'total_volume_billions')
        for _, state in top_states.iterrows():
            folium.CircleMarker(
                location=[39.8283, -98.5795],  # Placeholder coordinates
                radius=min(state['total_volume_billions'] / 10, 30),
                popup=f"{state['state_name']}<br>Volume: {state['total_volume_billions']:.1f}B<br>Type: {state['flow_type']}",
                color='red' if state['flow_type'] == 'Major Producer' else 'blue',
                fill=True,
                weight=2
            ).add_to(m)
        
        return m
    
    # Create the map
    m = folium.Map(location=[39.8283, -98.5795], zoom_start=4)
    
    # Create choropleth layer
    folium.Choropleth(
        geo_data=us_states,
        name='Gas Deliveries by State',
        data=df,
        columns=['state_abb', 'total_volume_billions'],
        key_on='feature.id',
        fill_color='RdYlBu_r',
        fill_opacity=0.8,
        line_opacity=0.3,
        legend_name='Total Gas Volume (Billions)',
        nan_fill_color='lightgrey',
        nan_fill_opacity=0.3
    ).add_to(m)
    
    # State center coordinates for proper positioning
    state_coords = {
        'AL': [32.806671, -86.79113], 'AZ': [33.729759, -111.431221], 'AR': [34.969704, -92.373123],
        'CA': [36.116203, -119.681564], 'CO': [39.059811, -105.311104], 'CT': [41.767, -72.677],
        'DE': [39.161921, -75.526755], 'DC': [38.4906, -77.0365], 'FL': [27.766279, -81.686783],
        'GA': [33.76, -84.39], 'ID': [44.240459, -114.478828], 'IL': [40.349457, -88.986137],
        'IN': [39.790942, -86.147685], 'IA': [42.035974, -93.620866], 'KS': [38.572954, -98.580103],
        'KY': [37.669337, -84.670067], 'LA': [31.169546, -91.867805], 'ME': [44.323535, -69.765261],
        'MD': [39.063946, -76.802101], 'MA': [42.2352, -71.0275], 'MI': [43.326618, -84.536095],
        'MN': [45.7326, -93.9196], 'MS': [32.320, -90.207], 'MO': [38.572954, -92.189283],
        'MT': [47.052952, -110.454353], 'NE': [41.590939, -99.675285], 'NV': [39.161921, -117.327670],
        'NH': [43.452492, -71.563896], 'NJ': [40.221741, -74.756138], 'NM': [34.307144, -106.018066],
        'NY': [42.659829, -75.615], 'NC': [35.771, -78.638], 'ND': [47.549668, -99.784012],
        'OH': [40.367474, -82.996216], 'OK': [35.482309, -97.534994], 'OR': [44.931109, -117.029159],
        'PA': [40.269789, -76.875613], 'RI': [41.82355, -71.422132], 'SC': [33.836082, -81.163727],
        'SD': [44.299782, -99.438828], 'TN': [35.771, -86.25], 'TX': [31.106, -97.6475],
        'UT': [39.161921, -111.313726], 'VT': [44.26639, -72.580536], 'VA': [37.54, -78.64],
        'WA': [47.042418, -122.893077], 'WV': [38.349497, -81.633294], 'WI': [44.268543, -89.616508],
        'WY': [42.755966, -107.302490]
    }
    
    # Add state markers with proper positioning and sizing
    for _, state in df.iterrows():
        # Get state coordinates
        coords = state_coords.get(state['state_abb'], [39.8283, -98.5795])
        
        # Enhanced colors matching our improved scheme
        color = {
            'Major Producer': '#228B22',     # Forest green
            'Balanced/Minor Producer': '#FF6347',  # Tomato  
            'Balanced': '#1E90FF',           # Dodger blue
            'Major Consumer': '#FF1493'      # Deep pink
        }.get(state['flow_type'], '#808080')
        
        # Scale radius based on volume (minimum 8, maximum 18)
        base_radius = 8
        volume_factor = min(state['total_volume_billions'] / 50, 4)  # Scale factor
        radius = base_radius + (volume_factor * 2.5)
        
        # Determine marker style based on net flow direction
        if state['net_flow'] > 50000:  # Major net exporter
            # Use upward triangle for exporters
            icon = folium.RegularPolygonMarker(
                location=coords,
                number_of_sides=3,  # Triangle
                radius=radius,
                rotation=0,  # Points up
                popup=f"""
                <b>{state['state_name']} ({state['state_abb']})</b><br>
                <b style="color:green;">NET EXPORTER ↗</b><br>
                Total Volume: {state['total_volume_billions']:.1f} Billion<br>
                Receipts: {state['receipt_count']:,} ({state['receipt_ratio']:.1f}%)<br>
                Deliveries: {state['delivery_count']:,}<br>
                Net Flow: +{state['net_flow']:,} (Export)<br>
                Flow Type: {state['flow_type']}<br>
                Primary Category: {state['primary_category']}<br>
                Pipelines: {state['unique_pipelines']} | Locations: {state['unique_locations']}
                """,
                color='white',
                fillColor=color,
                fill=True,
                fillOpacity=0.9,
                weight=3,
                opacity=1.0
            )
        elif state['net_flow'] < -50000:  # Major net importer
            # Use downward triangle for importers
            icon = folium.RegularPolygonMarker(
                location=coords,
                number_of_sides=3,  # Triangle
                radius=radius,
                rotation=180,  # Points down
                popup=f"""
                <b>{state['state_name']} ({state['state_abb']})</b><br>
                <b style="color:red;">NET IMPORTER ↙</b><br>
                Total Volume: {state['total_volume_billions']:.1f} Billion<br>
                Receipts: {state['receipt_count']:,} ({state['receipt_ratio']:.1f}%)<br>
                Deliveries: {state['delivery_count']:,}<br>
                Net Flow: {state['net_flow']:,} (Import)<br>
                Flow Type: {state['flow_type']}<br>
                Primary Category: {state['primary_category']}<br>
                Pipelines: {state['unique_pipelines']} | Locations: {state['unique_locations']}
                """,
                color='white',
                fillColor=color,
                fill=True,
                fillOpacity=0.9,
                weight=3,
                opacity=1.0
            )
        else:  # Balanced or minor flow
            # Use square for balanced states
            icon = folium.RegularPolygonMarker(
                location=coords,
                number_of_sides=4,  # Square
                radius=radius,
                rotation=45,  # Diamond orientation
                popup=f"""
                <b>{state['state_name']} ({state['state_abb']})</b><br>
                <b style="color:blue;">BALANCED ⇄</b><br>
                Total Volume: {state['total_volume_billions']:.1f} Billion<br>
                Receipts: {state['receipt_count']:,} ({state['receipt_ratio']:.1f}%)<br>
                Deliveries: {state['delivery_count']:,}<br>
                Net Flow: {state['net_flow']:,}<br>
                Flow Type: {state['flow_type']}<br>
                Primary Category: {state['primary_category']}<br>
                Pipelines: {state['unique_pipelines']} | Locations: {state['unique_locations']}
                """,
                color='white',
                fillColor=color,
                fill=True,
                fillOpacity=0.8,
                weight=2,
                opacity=1.0
            )
        
        icon.add_to(m)
    
    # Add enhanced legend showing flow directions and marker types
    legend_html = """
    <div style="position: fixed; 
                bottom: 50px; left: 50px; width: 280px; height: 160px; 
                background-color: white; border:2px solid grey; z-index:9999; 
                font-size:12px; font-weight: bold; padding: 10px">
    <b>Gas Flow Direction Legend</b><br>
    <div style="display: flex; align-items: center; margin: 5px 0;">
        <span style="color:#228B22; font-size:16px;">▲</span>&nbsp;<b style="color:green;">NET EXPORTERS</b><br>
        <small>&nbsp;&nbsp;&nbsp;High receipts > deliveries</small>
    </div>
    <div style="display: flex; align-items: center; margin: 5px 0;">
        <span style="color:#FF1493; font-size:16px;">▼</span>&nbsp;<b style="color:red;">NET IMPORTERS</b><br>
        <small>&nbsp;&nbsp;&nbsp;High deliveries > receipts</small>
    </div>
    <div style="display: flex; align-items: center; margin: 5px 0;">
        <span style="color:#1E90FF; font-size:16px;">◆</span>&nbsp;<b style="color:blue;">BALANCED</b><br>
        <small>&nbsp;&nbsp;&nbsp;Similar receipts & deliveries</small>
    </div>
    <hr style="margin: 5px 0;">
    <i class="fa fa-square" style="color:lightgrey"></i> <small>No Interstate Pipelines (AK, HI, VT)</small>
    </div>
    """
    m.get_root().html.add_child(folium.Element(legend_html))
    
    # Add layer control
    folium.LayerControl().add_to(m)
    
    logger.info("Gas flow map | output=folium_map_object | features=choropleth+markers+legend for {} states", len(df))
    return m


def create_plotly_choropleth(df: pd.DataFrame) -> go.Figure:
    """Create Plotly choropleth map.
    
    Args:
        df: DataFrame with state volume data
        
    Returns:
        go.Figure: Interactive Plotly choropleth showing gas volume by state
    """
    logger.info("Gas flow map | input=state_volume_data | purpose=create Plotly USA choropleth map")
    
    # Create the choropleth map
    fig = px.choropleth(
        df,
        locations='state_abb',
        color='total_volume_billions',
        hover_name='state_name',
        hover_data={
            'total_volume_billions': ':,.1f',
            'flow_type': True,
            'receipt_ratio': ':,.1f',
            'unique_pipelines': True,
            'unique_locations': True
        },
        locationmode='USA-states',
        color_continuous_scale='Turbo',
        title='Natural Gas Deliveries by State (Billions of Units)',
        labels={'total_volume_billions': 'Volume (Billions)'}
    )
    
    fig.update_layout(
        geo=dict(
            scope='usa',
            projection=go.layout.geo.Projection(type='albers usa'),
            showlakes=True,
            lakecolor='rgb(255, 255, 255)'
        ),
        title_x=0.5,
        width=1200,
        height=600
    )
    
    logger.info("Gas flow map | output=plotly_choropleth | dimensions={}x{} with volume color scale", fig.layout.width, fig.layout.height)
    return fig


def create_flow_direction_map(df: pd.DataFrame) -> go.Figure:
    """Create scatter plot showing production vs consumption patterns.
    
    Args:
        df: DataFrame with state flow and volume data
        
    Returns:
        go.Figure: Scatter plot of total volume vs net flow by state
    """
    logger.info("Gas flow map | input=state_flow_patterns | purpose=create production vs consumption scatter plot")
    
    # Create scatter plot showing net flow vs total volume
    fig = px.scatter(
        df,
        x='total_volume_billions',
        y='net_flow',
        size='unique_locations',
        color='flow_type',
        hover_name='state_name',
        hover_data={
            'receipt_ratio': ':,.1f',
            'unique_pipelines': True,
            'primary_category': True
        },
        title='Gas Flow Patterns: Production vs Consumption States',
        labels={
            'total_volume_billions': 'Total Volume (Billions)',
            'net_flow': 'Net Flow (Positive = Net Exporter)',
            'unique_locations': 'Pipeline Locations'
        },
        color_discrete_map={
            'Major Producer': '#228B22',  # Forest green (brighter)
            'Balanced/Minor Producer': '#FF6347',  # Tomato (brighter orange-red)
            'Balanced': '#1E90FF',  # Dodger blue (brighter)
            'Major Consumer': '#FF1493'  # Deep pink (more visible than crimson)
        }
    )
    
    # Add horizontal line at y=0 to separate producers from consumers
    fig.add_hline(y=0, line_dash="dash", line_color="gray", 
                  annotation_text="Net Flow = 0 (Balanced)")
    
    fig.update_layout(
        xaxis_title="Total Gas Volume (Billions)",
        yaxis_title="Net Flow (Receipts - Deliveries)",
        title_x=0.5,
        width=1200,
        height=700,
        showlegend=True
    )
    
    logger.info("Gas flow map | output=flow_direction_scatter | dimensions={}x{} showing producer/consumer patterns", fig.layout.width, fig.layout.height)
    return fig


def create_top_states_bar_chart(df: pd.DataFrame) -> go.Figure:
    """Create bar chart of top states by volume.
    
    Args:
        df: DataFrame with state volume data
        
    Returns:
        go.Figure: Bar chart showing top 15 states by gas volume
    """
    logger.info("Gas flow map | input=state_volume_rankings | purpose=create top 15 states bar chart")
    
    top_15 = df.nlargest(15, 'total_volume_billions')
    
    fig = px.bar(
        top_15,
        x='state_abb',
        y='total_volume_billions',
        color='flow_type',
        hover_name='state_name',
        hover_data={
            'receipt_ratio': ':,.1f',
            'unique_pipelines': True,
            'primary_category': True
        },
        title='Top 15 States by Natural Gas Volume',
        labels={
            'total_volume_billions': 'Volume (Billions)',
            'state_abb': 'State'
        },
        color_discrete_map={
            'Major Producer': '#228B22',  # Forest green (brighter)
            'Balanced/Minor Producer': '#FF6347',  # Tomato (brighter orange-red)
            'Balanced': '#1E90FF',  # Dodger blue (brighter)
            'Major Consumer': '#FF1493'  # Deep pink (more visible than crimson)
        }
    )
    
    fig.update_layout(
        title_x=0.5,
        width=1200,
        height=600,
        xaxis_tickangle=-45
    )
    
    logger.info("Gas flow map | output=top_states_bar_chart | top_states_count=15 with flow type colors")
    return fig


def save_maps(folium_map: folium.Map, plotly_figs: Dict[str, go.Figure]) -> None:
    """Save all maps to HTML files.
    
    Args:
        folium_map: Interactive Folium map to save
        plotly_figs: Dictionary of Plotly figures to save
    """
    logger.info("Gas flow map | input=map_objects | purpose=save interactive maps to HTML files")
    
    # Save maps to temporal_analysis results directory using centralized paths
    out_base = results_dir() / "temporal_analysis" / "eda" / "maps"
    out_base.mkdir(parents=True, exist_ok=True)
    
    # Save Folium map
    folium_map.save(out_base / 'gas_flow_interactive_map.html')
    
    # Save Plotly figures
    plot(plotly_figs['choropleth'], 
         filename=str(out_base / 'gas_deliveries_choropleth.html'),
         auto_open=False)
    
    plot(plotly_figs['flow_direction'], 
         filename=str(out_base / 'gas_flow_patterns.html'),
         auto_open=False)
    
    plot(plotly_figs['top_states'], 
         filename=str(out_base / 'top_states_volume.html'),
         auto_open=False)
    
    logger.info("Gas flow map | output=4_html_files | directory={} | files=[interactive_map, choropleth, flow_patterns, top_states]", out_base)


def print_summary(df: pd.DataFrame) -> None:
    """Print key insights from the data.
    
    Args:
        df: DataFrame with state flow data for summary analysis
    """
    logger.info("Gas flow map | input=merged_state_data | purpose=generate console summary of flow patterns and regional distributions")
    print("\n" + "="*60)
    print("🎯 KEY INSIGHTS: NATURAL GAS FLOW PATTERNS")
    print("="*60)
    
    # Top producers (net exporters)
    producers = df[df['net_flow'] > 100000].nlargest(5, 'net_flow')
    print("\n🏭 TOP PRODUCING STATES (Net Exporters):")
    for _, state in producers.iterrows():
        print(f"   {state['state_abb']}: {state['total_volume_billions']:.1f}B volume, {state['receipt_ratio']:.1f}% receipts")
    
    # Top consumers (net importers) 
    consumers = df[df['net_flow'] < -100000].nsmallest(5, 'net_flow')
    print("\n🏠 TOP CONSUMING STATES (Net Importers):")
    for _, state in consumers.iterrows():
        print(f"   {state['state_abb']}: {state['total_volume_billions']:.1f}B volume, {state['receipt_ratio']:.1f}% receipts")
    
    # Regional patterns
    print(f"\n📍 REGIONAL DISTRIBUTION:")
    if 'region' in df.columns:
        regional = df.groupby('region').agg({
            'total_volume_billions': 'sum',
            'state_abb': 'count'
        }).round(1)
        for region, data in regional.iterrows():
            print(f"   {region}: {data['total_volume_billions']:.1f}B volume across {data['state_abb']} states")
    
    print("\n🗺️ MAPS CREATED:")
    print("   • Interactive Choropleth Map (Folium)")
    print("   • State Volume Choropleth (Plotly)")  
    print("   • Flow Direction Patterns (Plotly)")
    print("   • Top States Bar Chart (Plotly)")
    print("="*60)


def analyze_gas_flow_patterns() -> Tuple[folium.Map, Dict[str, go.Figure]]:
    """Complete gas flow mapping analysis pipeline.
    
    Returns:
        Tuple of (folium_map, plotly_figures_dict)
    """
    logger.info("Starting complete gas flow mapping analysis pipeline")
    
    # Load and prepare data
    df = load_state_data()
    
    # Create maps
    folium_map = create_folium_map(df)
    
    plotly_figs = {
        'choropleth': create_plotly_choropleth(df),
        'flow_direction': create_flow_direction_map(df),
        'top_states': create_top_states_bar_chart(df)
    }
    
    # Save maps
    save_maps(folium_map, plotly_figs)
    
    # Print summary
    print_summary(df)
    
    logger.info("Gas flow mapping analysis completed successfully")
    return folium_map, plotly_figs


def main() -> None:
    """Main execution function for gas flow mapping analysis."""
    print("🧘‍♀️ Natural Gas State Flow Mapping")
    print("="*50)
    
    try:
        folium_map, plotly_figs = analyze_gas_flow_patterns()
        print("\n🎉 SUCCESS! All maps created and saved.")
        print("\nOpen the HTML files in your browser to explore the interactive visualizations!")
        
    except Exception as e:
        logger.error("Gas flow mapping failed: {}", e)
        print(f"❌ ERROR: {e}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    main()