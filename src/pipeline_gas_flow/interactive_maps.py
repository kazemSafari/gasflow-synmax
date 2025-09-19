#!/usr/bin/env python3
"""
Interactive Maps Generator  
🧘‍♀️ Merged regional mapping + gas flow visualization

This module provides comprehensive interactive map generation for gas pipeline 
flow analysis, producing HTML visualizations with full interactivity.

Generated Maps:
    - usa_regional_map.html: Regional choropleth map (4 regions) with volume
      distribution annotations and color coding
    - gas_flow_interactive_map.html: Folium map with triangular/square markers
      showing state flow types (Major Producer/Consumer/Balanced) 
    - gas_deliveries_choropleth.html: Plotly state choropleth by volume
    - gas_flow_patterns.html: Scatter plot of production vs consumption patterns
    - top_states_volume.html: Bar chart of top 15 states by volume

Key Functions:
    - prepare_comprehensive_data(): Loads and processes regional and state data
    - generate_regional_map(): Creates USA regional choropleth
    - generate_folium_interactive_map(): Creates Folium map with flow type markers
    - generate_state_choropleth(): Creates Plotly state volume choropleth  
    - generate_flow_patterns_scatter(): Creates flow direction scatter plot
    - generate_top_states_bar(): Creates top states bar chart
    - generate_all_interactive_maps(): Main function generating all 5 maps

Data Processing:
    - Regional aggregation using config/region_mapping.json
    - State-level flow classification (Producer/Consumer/Balanced)
    - Dynamic marker sizing based on net flow magnitude
    - Consistent color schemes across all visualizations

Output Location:
    results/pipeline_gas_flow/interactive_maps/ with supporting data files

Dependencies:
    - pandas, numpy: Data processing
    - plotly, folium: Interactive mapping
    - json, urllib: Data loading for geospatial features
    - src.utils.paths: Path management
    
Usage:
    python -m src.pipeline_gas_flow.interactive_maps
    
    or programmatically:
    from src.pipeline_gas_flow import generate_all_interactive_maps  
    generate_all_interactive_maps()
"""

import pandas as pd
import numpy as np
import folium
import plotly.express as px
import plotly.graph_objects as go
from plotly.offline import plot
import json
from urllib.request import urlopen
from pathlib import Path
from typing import Dict, Tuple, List
import warnings
warnings.filterwarnings('ignore')

from src.utils.paths import get_repo_root, results_dir, get_canonical_data_file

# Configuration
DATA_FILE = get_canonical_data_file()
OUTPUT_DIR = results_dir() / "pipeline_gas_flow" / "interactive_maps"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# Region mapping configuration file
REGION_MAP_JSON = get_repo_root() / "config" / "region_mapping.json"

# Regional colors
DEFAULT_REGION_COLORS: Dict[str, str] = {
    'Northeast': '#1f77b4',  # blue
    'Midwest':   '#2ca02c',  # green
    'South':     '#ff7f0e',  # orange
    'West':      '#9467bd',  # purple
}

REGION_COLORS: Dict[str, str] = {}

def prepare_comprehensive_data() -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Load and prepare all data for both regional and state-level analysis."""
    
    print("📁 Loading comprehensive data for interactive mapping...")
    df = pd.read_parquet(DATA_FILE)
    
    # Clean data
    df = df.dropna(subset=['scheduled_quantity', 'state_abb'])
    df['abs_volume'] = df['scheduled_quantity'].abs()
    df['flow_direction'] = df['rec_del_sign'].map({1: 'Receipt', -1: 'Delivery'})
    
    # --- REGIONAL DATA PREPARATION ---
    
    # Load region mapping
    with open(REGION_MAP_JSON, 'r') as f:
        map_json = json.load(f)
    state_to_region = {abbr.upper(): v.get('region') for abbr, v in map_json.items()}
    
    # Set up region colors
    present_regions = list(set(state_to_region.values()))
    global REGION_COLORS
    REGION_COLORS = {r: DEFAULT_REGION_COLORS.get(r, '#888888') for r in present_regions}
    
    # Regional aggregation
    regional_slim = df[['state_abb', 'scheduled_quantity']].copy()
    regional_slim['state_abb'] = regional_slim['state_abb'].astype(str).str.upper().str.strip()
    
    regional_state_stats = (
        regional_slim.groupby('state_abb', as_index=False)
            .agg(total_records=('state_abb', 'size'), total_volume=('scheduled_quantity', 'sum'))
    )
    
    regional_state_stats['region'] = regional_state_stats['state_abb'].map(state_to_region).fillna('Unknown')
    regional_state_stats = regional_state_stats[regional_state_stats['region'] != 'Unknown'].copy()
    
    # Regional statistics
    region_stats = (
        regional_state_stats.groupby('region', as_index=False)
            .agg(total_records=('total_records', 'sum'), total_volume=('total_volume', 'sum'))
    )
    
    grand_total = float(region_stats['total_volume'].sum())
    region_stats['regional_share_pct'] = (region_stats['total_volume'] / grand_total) * 100.0
    
    present_state_counts = regional_state_stats.groupby('region')['state_abb'].nunique()
    region_stats['state_count'] = region_stats['region'].map(present_state_counts).astype(int)
    
    # Add regional info back to state stats
    regional_state_stats['regional_share_pct'] = regional_state_stats['region'].map(
        region_stats.set_index('region')['regional_share_pct']
    )
    regional_state_stats['region_state_count'] = regional_state_stats['region'].map(
        region_stats.set_index('region')['state_count']
    ).astype(int)
    
    # --- STATE-LEVEL DATA PREPARATION ---
    
    state_stats = df.groupby('state_abb').agg({
        'abs_volume': ['sum', 'count'],
        'rec_del_sign': lambda x: (x == 1).sum(),
        'scheduled_quantity': 'count',
        'pipeline_name': 'nunique',
        'loc_name': 'nunique'
    })
    
    state_stats.columns = ['total_volume', 'transaction_count', 'receipts', 'total_transactions', 'unique_pipelines', 'unique_locations']
    
    # Calculate flow metrics
    state_stats['deliveries'] = state_stats['total_transactions'] - state_stats['receipts']
    state_stats['receipt_count'] = state_stats['receipts']  # Add for compatibility
    state_stats['delivery_count'] = state_stats['deliveries']  # Add for compatibility
    state_stats['receipt_ratio'] = (state_stats['receipts'] / state_stats['total_transactions'] * 100).fillna(0)
    state_stats['net_flow'] = state_stats['receipts'] - state_stats['deliveries']
    
    # Add state names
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
    
    state_stats['state_name'] = state_stats.index.map(state_names)
    state_stats['total_volume_billions'] = state_stats['total_volume'] / 1e9
    
    # Classify flow types
    def classify_flow_type(receipt_ratio):
        if receipt_ratio >= 60:
            return 'Major Producer'
        elif receipt_ratio >= 40:
            return 'Balanced/Minor Producer'
        elif receipt_ratio >= 25:
            return 'Balanced'
        else:
            return 'Major Consumer'
    
    state_stats['flow_type'] = state_stats['receipt_ratio'].apply(classify_flow_type)
    
    # Add primary category
    primary_categories = df.groupby('state_abb')['category_short'].agg(
        lambda x: x.mode().iloc[0] if not x.mode().empty else 'Unknown'
    )
    state_stats['primary_category'] = primary_categories
    
    print(f"📊 Prepared data: {len(region_stats)} regions, {len(state_stats)} states")
    return regional_state_stats, region_stats, state_stats.reset_index()

def generate_regional_map(regional_state_stats: pd.DataFrame, region_stats: pd.DataFrame) -> go.Figure:
    """Generate USA regional choropleth map."""
    
    print("🌍 Creating USA Regional Map...")
    
    # Prepare data for choropleth
    df = regional_state_stats.copy()
    df.rename(columns={'region_state_count': 'state_count'}, inplace=True)
    df = df[df['region'].isin(REGION_COLORS.keys())].copy()

    fig = px.choropleth(
        df,
        locations='state_abb',
        color='region',
        locationmode='USA-states',
        color_discrete_map=REGION_COLORS,
        custom_data=df[['region', 'regional_share_pct', 'state_count']],
        hover_data=[],
        title='US Natural Gas Pipeline Regions'
    )

    fig.update_traces(
        hovertemplate=(
            '<b>%{customdata[0]}</b><br>'
            'State: %{location}<br>'
            'Regional Volume: %{customdata[1]:.1f}%<br>'
            'States in Region: %{customdata[2]}<br>'
            '<extra></extra>'
        )
    )

    fig.update_layout(
        geo=dict(
            scope='usa',
            projection=go.layout.geo.Projection(type='albers usa'),
            showlakes=True,
            lakecolor='rgb(255,255,255)'
        ),
        width=2300,
        height=1400,
        font=dict(size=16),
        title=dict(text='US Natural Gas Pipeline Regions', x=0.5, xanchor='center',
                   font=dict(size=26, family='Arial Black'))
    )

    # Add annotation boxes
    positions = {
        'Northeast': (0.76, 0.55),
        'South':     (0.62, 0.34),
        'West':      (0.18, 0.86),
        'Midwest':   (0.46, 0.56),
    }
    
    annotations = []
    for _, row in region_stats.iterrows():
        r = row['region']
        pct = row['regional_share_pct']
        cnt = int(row['state_count'])
        x, y = positions.get(r, (0.5, 0.5))
        annotations.append(dict(
            x=x, y=y,
            text=f"<b>{r}</b><br>{pct:.1f}% Volume<br>{cnt} States",
            showarrow=False,
            bgcolor=REGION_COLORS[r],
            bordercolor='white', borderwidth=3,
            font=dict(color='white', size=16)
        ))

    fig.update_layout(annotations=annotations)
    return fig

def generate_folium_interactive_map(state_stats: pd.DataFrame) -> folium.Map:
    """Generate Folium interactive map with state markers."""
    
    print("🗺️ Creating Folium Interactive Map...")
    
    # Get US states geojson
    us_states_url = 'https://raw.githubusercontent.com/PublicaMundi/MappingAPI/master/data/geojson/us-states.json'
    
    try:
        with urlopen(us_states_url) as response:
            us_states = json.load(response)
    except:
        print("⚠️ Could not load US states geojson, creating basic map...")
        return folium.Map(location=[39.8283, -98.5795], zoom_start=4)
    
    # State coordinates
    state_coords = {
        'AL': [32.806671, -86.791130], 'AZ': [33.729759, -111.431221], 'AR': [34.969704, -92.373123],
        'CA': [36.116203, -119.681564], 'CO': [39.059811, -105.311104], 'CT': [41.597782, -72.755371],
        'DE': [39.318523, -75.507141], 'DC': [38.906498, -77.037932], 'FL': [27.766279, -81.686783],
        'GA': [33.040619, -83.643074], 'ID': [44.240459, -114.478828], 'IL': [40.349457, -88.986137],
        'IN': [39.849426, -86.258278], 'IA': [42.011539, -93.210526], 'KS': [38.526600, -96.726486],
        'KY': [37.668140, -84.670067], 'LA': [31.169546, -91.867805], 'ME': [44.323535, -69.765261],
        'MD': [39.063946, -76.802101], 'MA': [42.230171, -71.530106], 'MI': [43.326618, -84.536095],
        'MN': [45.694454, -93.900192], 'MS': [32.741646, -89.678696], 'MO': [38.456085, -92.288368],
        'MT': [47.042418, -109.633835], 'NE': [41.125370, -98.268082], 'NV': [38.313515, -117.055374],
        'NH': [43.452492, -71.563896], 'NJ': [40.298904, -74.521011], 'NM': [34.840515, -106.248482],
        'NY': [42.165726, -74.948051], 'NC': [35.630066, -79.806419], 'ND': [47.528912, -99.784012],
        'OH': [40.388783, -82.764915], 'OK': [35.565342, -96.928917], 'OR': [44.572021, -122.070938],
        'PA': [40.590752, -77.209755], 'RI': [41.680893, -71.511780], 'SC': [33.856892, -80.945007],
        'SD': [44.299782, -99.438828], 'TN': [35.747845, -86.692345], 'TX': [31.054487, -97.563461],
        'UT': [40.150032, -111.862434], 'VT': [44.045876, -72.710686], 'VA': [37.769337, -78.169968],
        'WA': [47.400902, -121.490494], 'WV': [38.491226, -80.954570], 'WI': [44.268543, -89.616508],
        'WY': [42.755966, -107.302490]
    }
    
    # Create base map
    folium_map = folium.Map(location=[39.8283, -98.5795], zoom_start=4)
    
    # Add choropleth layer
    folium.Choropleth(
        geo_data=us_states,
        name='State Volume',
        data=state_stats,
        columns=['state_abb', 'total_volume_billions'],
        key_on='feature.properties.name',
        fill_color='YlOrRd',
        fill_opacity=0.7,
        line_opacity=0.2,
        legend_name='Gas Volume (Billions)'
    ).add_to(folium_map)
    
    # Add state markers with proper positioning and sizing (matching original)
    for _, state in state_stats.iterrows():
        state_abb = state['state_abb']
        if state_abb in state_coords:
            coords = state_coords[state_abb]
            
            # Enhanced colors matching original scheme
            color = {
                'Major Producer': '#228B22',     # Forest green
                'Balanced/Minor Producer': '#FF6347',  # Tomato  
                'Balanced': '#1E90FF',           # Dodger blue
                'Major Consumer': '#FF1493'      # Deep pink
            }.get(state['flow_type'], '#808080')
            
            # Dynamic sizing based on volume (matching original)
            base_radius = 8
            volume_factor = min(state['total_volume_billions'] / 50, 4)  # Scale factor
            radius = base_radius + (volume_factor * 2.5)
            
            # Determine marker style based on net flow direction (matching original)
            if state['net_flow'] > 50000:  # Major net exporter
                # Use upward triangle for exporters
                icon = folium.RegularPolygonMarker(
                    location=coords,
                    number_of_sides=3,  # Triangle
                    radius=radius,
                    rotation=0,  # Points up
                    popup=f"""
                    <b>{state['state_name']} ({state_abb})</b><br>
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
                    <b>{state['state_name']} ({state_abb})</b><br>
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
                    <b>{state['state_name']} ({state_abb})</b><br>
                    <b style="color:blue;">BALANCED ⇄</b><br>
                    Total Volume: {state['total_volume_billions']:.1f} Billion<br>
                    Receipts: {state['receipt_count']:,} ({state['receipt_ratio']:.1f}%)<br>
                    Deliveries: {state['delivery_count']:,}<br>
                    Net Flow: {state['net_flow']:,} (Balanced)<br>
                    Flow Type: {state['flow_type']}<br>
                    Primary Category: {state['primary_category']}<br>
                    Pipelines: {state['unique_pipelines']} | Locations: {state['unique_locations']}
                    """,
                    color='white',
                    fillColor=color,
                    fill=True,
                    fillOpacity=0.8,
                    weight=3,
                    opacity=1.0
                )
            
            icon.add_to(folium_map)
    
    # Add enhanced legend showing flow directions and marker types (matching original)
    legend_html = """
    <div style="position: fixed; 
                bottom: 50px; left: 50px; width: 280px; height: 160px; 
                background-color: white; border:2px solid grey; z-index:9999; 
                font-size:14px; padding: 10px; box-shadow: 0 0 15px rgba(0,0,0,0.2);
                ">
    <p><b>Gas Flow Direction Legend</b><br>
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
    <small><i>Marker size = volume scale</i></small>
    </div>
    """
    folium_map.get_root().html.add_child(folium.Element(legend_html))
    
    folium.LayerControl().add_to(folium_map)
    return folium_map

def generate_state_choropleth(state_stats: pd.DataFrame) -> go.Figure:
    """Generate Plotly state volume choropleth."""
    
    print("📊 Creating State Volume Choropleth...")
    
    fig = px.choropleth(
        state_stats,
        locations='state_abb',
        color='total_volume_billions',
        hover_name='state_name',
        hover_data={
            'flow_type': True,
            'receipt_ratio': ':,.1f',
            'unique_pipelines': True,
            'primary_category': True
        },
        locationmode='USA-states',
        color_continuous_scale='Turbo',
        title='US Natural Gas Volume by State (Billions)',
        labels={'total_volume_billions': 'Volume (Billions)'}
    )
    
    fig.update_layout(
        title_x=0.5,
        geo=dict(scope='usa'),
        width=1200,
        height=700
    )
    
    return fig

def generate_flow_patterns_scatter(state_stats: pd.DataFrame) -> go.Figure:
    """Generate flow direction patterns scatter plot."""
    
    print("🔄 Creating Flow Patterns Scatter Plot...")
    
    fig = px.scatter(
        state_stats,
        x='total_volume_billions',
        y='net_flow',
        color='flow_type',
        size='unique_locations',
        hover_name='state_name',
        hover_data={
            'receipt_ratio': ':,.1f',
            'unique_pipelines': True
        },
        title='Gas Flow Patterns: Production vs Consumption',
        labels={
            'total_volume_billions': 'Total Volume (Billions)',
            'net_flow': 'Net Flow (Receipt - Delivery)',
            'unique_locations': 'Number of Locations'
        },
        color_discrete_map={
            'Major Producer': '#228B22',
            'Balanced/Minor Producer': '#FF6347',
            'Balanced': '#1E90FF',
            'Major Consumer': '#FF1493'
        }
    )
    
    # Add zero line
    fig.add_hline(y=0, line_dash="dash", line_color="gray", 
                  annotation_text="Balanced Flow", annotation_position="bottom right")
    
    fig.update_layout(
        title_x=0.5,
        width=1200,
        height=600
    )
    
    return fig

def generate_top_states_bar(state_stats: pd.DataFrame) -> go.Figure:
    """Generate top states bar chart."""
    
    print("📈 Creating Top States Bar Chart...")
    
    top_15 = state_stats.nlargest(15, 'total_volume_billions')
    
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
            'Major Producer': '#228B22',
            'Balanced/Minor Producer': '#FF6347',
            'Balanced': '#1E90FF',
            'Major Consumer': '#FF1493'
        }
    )
    
    fig.update_layout(
        title_x=0.5,
        width=1200,
        height=600,
        xaxis_tickangle=-45
    )
    
    return fig

def save_all_maps(regional_map: go.Figure, folium_map: folium.Map, plotly_figs: Dict[str, go.Figure]) -> None:
    """Save all interactive maps to HTML files."""
    
    print("💾 Saving all interactive maps...")
    
    # Save regional map
    regional_map.write_html(OUTPUT_DIR / 'usa_regional_map.html')
    
    # Save Folium map
    folium_map.save(OUTPUT_DIR / 'gas_flow_interactive_map.html')
    
    # Save Plotly figures
    plot(plotly_figs['choropleth'], 
         filename=str(OUTPUT_DIR / 'gas_deliveries_choropleth.html'),
         auto_open=False)
    
    plot(plotly_figs['flow_patterns'], 
         filename=str(OUTPUT_DIR / 'gas_flow_patterns.html'),
         auto_open=False)
    
    plot(plotly_figs['top_states'], 
         filename=str(OUTPUT_DIR / 'top_states_volume.html'),
         auto_open=False)
    
    print(f"✅ Saved 5 HTML files to: {OUTPUT_DIR}")

def generate_all_interactive_maps():
    """Main function: Generate all interactive maps."""
    
    print("🗺️ Generating All Interactive Maps")
    print("=" * 60)
    
    # Prepare comprehensive data
    regional_state_stats, region_stats, state_stats = prepare_comprehensive_data()
    
    # Generate all maps
    print("\n🎯 Creating 5 Interactive Maps:")
    
    # 1. Regional choropleth
    regional_map = generate_regional_map(regional_state_stats, region_stats)
    
    # 2. Folium interactive map
    folium_map = generate_folium_interactive_map(state_stats)
    
    # 3-5. Plotly figures
    plotly_figs = {
        'choropleth': generate_state_choropleth(state_stats),
        'flow_patterns': generate_flow_patterns_scatter(state_stats),
        'top_states': generate_top_states_bar(state_stats)
    }
    
    # Save all maps
    save_all_maps(regional_map, folium_map, plotly_figs)
    
    # Save data files
    regional_state_stats.to_csv(OUTPUT_DIR / 'regional_mapping_data.csv', index=False)
    region_stats.to_csv(OUTPUT_DIR / 'regional_stats.csv', index=False)
    state_stats.to_csv(OUTPUT_DIR / 'state_flow_data.csv', index=False)
    
    # Print summary
    print("\n🎯 Summary:")
    
    # Regional summary
    print("\n🌍 Regional Volume Summary:")
    for _, r in region_stats.iterrows():
        print(f"   {r['region']:>10}: {r['regional_share_pct']:>5.1f}% ({int(r['state_count']):>2} states)")
    
    # Flow patterns summary
    producers = state_stats[state_stats['net_flow'] > 100000].nlargest(5, 'net_flow')
    consumers = state_stats[state_stats['net_flow'] < -100000].nsmallest(5, 'net_flow')
    
    print(f"\n🏭 TOP PRODUCING STATES:")
    for _, state in producers.iterrows():
        print(f"   {state['state_abb']}: {state['total_volume_billions']:.1f}B volume, {state['receipt_ratio']:.1f}% receipts")
    
    print(f"\n🏠 TOP CONSUMING STATES:")
    for _, state in consumers.iterrows():
        print(f"   {state['state_abb']}: {state['total_volume_billions']:.1f}B volume, {state['receipt_ratio']:.1f}% receipts")
    
    print("\n🗺️ Generated Maps:")
    print("   1. usa_regional_map.html (Regional choropleth)")
    print("   2. gas_flow_interactive_map.html (Folium with markers)")
    print("   3. gas_deliveries_choropleth.html (State choropleth)")
    print("   4. gas_flow_patterns.html (Flow direction scatter)")
    print("   5. top_states_volume.html (Top states bar chart)")
    
    print(f"\n📁 Results saved to: {OUTPUT_DIR}")
    
    # Save metadata
    metadata = {
        'generated_at': pd.Timestamp.now().isoformat(),
        'source_data': str(DATA_FILE),
        'total_regions': len(region_stats),
        'total_states': len(state_stats),
        'total_volume_billions': float(state_stats['total_volume_billions'].sum()),
        'producer_states': len(producers),
        'consumer_states': len(consumers),
        'maps_generated': 5
    }
    
    with open(OUTPUT_DIR / "metadata.json", 'w') as f:
        json.dump(metadata, f, indent=2)
    
    return metadata

if __name__ == "__main__":
    generate_all_interactive_maps()
