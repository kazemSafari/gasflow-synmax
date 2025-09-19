#!/usr/bin/env python3
"""
Analysis Charts Generator
🧘‍♀️ Merged transaction flow + geographic visualization charts

This module provides self-contained chart generation for gas pipeline analysis,
producing static PNG visualizations from the canonical dataset.

Generated Charts:
    - flow_category_cross_analysis.png: Horizontal bar chart showing net flow 
      by category (Receipt - Delivery) for all available categories
    - geographic_analysis.png: State flow balance distribution showing count
      of states by flow type (Net Exporter/Importer/Balanced)

Key Functions:
    - create_transaction_flow_chart(): Generates net flow by category analysis
    - create_geographic_charts(): Generates flow balance distribution chart  
    - generate_all_analysis_charts(): Main function to generate both charts

Data Source:
    Uses canonical_dataset.parquet via get_canonical_data_file() for consistency
    
Output Location:
    results/pipeline_gas_flow/charts/ with supporting CSV files and metadata

Dependencies:
    - pandas, numpy: Data processing
    - matplotlib, plotly: Visualization  
    - src.utils.paths: Path management
    
Usage:
    python -m src.pipeline_gas_flow.analysis_charts
    
    or programmatically:
    from src.pipeline_gas_flow import generate_all_analysis_charts
    generate_all_analysis_charts()
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
import json
from datetime import datetime
import warnings
warnings.filterwarnings('ignore')

from src.utils.paths import get_repo_root, results_dir, get_canonical_data_file

# Configuration
DATA_FILE = get_canonical_data_file()
OUTPUT_DIR = results_dir() / "pipeline_gas_flow" / "charts"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# Plotting configuration
plt.style.use('default')
sns.set_palette("husl")
plt.rcParams['figure.figsize'] = (12, 6)
plt.rcParams['font.size'] = 10
plt.rcParams['axes.grid'] = True
plt.rcParams['savefig.dpi'] = 150
plt.rcParams['figure.max_open_warning'] = 0
plt.ioff()

def generate_transaction_flow_chart() -> dict:
    """Generate the transaction flow category cross analysis chart."""
    
    print("🔄 Generating Transaction Flow Category Cross Analysis")
    print("=" * 60)
    
    # Load data
    print(f"📁 Loading data from: {DATA_FILE}")
    df = pd.read_parquet(DATA_FILE)
    
    # Exclude non-analytical columns
    excluded_cols = ['latitude', 'longitude', 'country_name']
    df = df[[col for col in df.columns if col not in excluded_cols]].copy()
    df = df.dropna(subset=['scheduled_quantity'])
    df['abs_volume'] = df['scheduled_quantity'].abs()
    
    print(f"📊 Dataset: {len(df):,} records")
    
    # Create flow direction column
    df['flow_direction'] = df['rec_del_sign'].map({1: 'Receipt', -1: 'Delivery'})
    
    # Calculate flow by category analysis
    flow_category_analysis = df.groupby(['category_short', 'flow_direction']).agg({
        'scheduled_quantity': ['count', 'sum'],
        'abs_volume': 'sum'
    }).round(2)
    
    flow_category_analysis.columns = ['transaction_count', 'net_volume', 'total_volume']
    flow_category_analysis = flow_category_analysis.reset_index()
    
    # Create cross-tabulation for visualization
    flow_category_cross = df.pivot_table(
        values='abs_volume',
        index='category_short',
        columns='flow_direction',
        aggfunc='sum',
        fill_value=0
    )
    
    # Convert to billions for better readability
    flow_category_cross = flow_category_cross / 1e9
    
    # Sort by total volume (Receipt + Delivery)
    flow_category_cross['total'] = flow_category_cross.sum(axis=1)
    flow_category_cross = flow_category_cross.sort_values('total', ascending=False)
    
    # Get top 10 categories for visualization
    top_categories = flow_category_cross.head(10).drop('total', axis=1)
    
    print(f"📊 Top categories by volume:")
    for i, (category, row) in enumerate(top_categories.iterrows(), 1):
        receipt_vol = row.get('Receipt', 0)
        delivery_vol = row.get('Delivery', 0)  
        total_vol = receipt_vol + delivery_vol
        print(f"  {i:2d}. {category:<15} - Receipt: {receipt_vol:>8.1f}B, Delivery: {delivery_vol:>8.1f}B, Total: {total_vol:>8.1f}B")
    
    # Create the visualization - exact copy from original code
    plt.figure(figsize=(14, 10))
    
    if len(top_categories) > 0 and 'Receipt' in top_categories.columns and 'Delivery' in top_categories.columns:
        categories = top_categories.index
        x = np.arange(len(categories))
        width = 0.35
        
        receipts = top_categories['Receipt']
        deliveries = top_categories['Delivery']
        
        plt.bar(x - width/2, receipts, width, label='Receipts', color='lightgreen', alpha=0.8, edgecolor='green')
        plt.bar(x + width/2, deliveries, width, label='Deliveries', color='lightcoral', alpha=0.8, edgecolor='red')
        
        # Add value labels on bars
        for i in range(len(categories)):
            # Receipt labels
            plt.text(x[i] - width/2, receipts.iloc[i] + receipts.iloc[i]*0.01, 
                    f'{receipts.iloc[i]:.1f}B', ha='center', va='bottom', fontsize=9, fontweight='bold')
            # Delivery labels  
            plt.text(x[i] + width/2, deliveries.iloc[i] + deliveries.iloc[i]*0.01,
                    f'{deliveries.iloc[i]:.1f}B', ha='center', va='bottom', fontsize=9, fontweight='bold')
        
        plt.title('Receipt vs Delivery Volume by Category (Top 10)', fontsize=12, fontweight='bold')
        plt.ylabel('Volume (Billions)', fontsize=10)
        plt.xticks(x, categories, rotation=45)
        plt.legend()
        plt.grid(axis='y', alpha=0.3)
        
        plt.tight_layout()
        plt.savefig(OUTPUT_DIR / "flow_category_cross_analysis.png", dpi=150, bbox_inches='tight')
        plt.close()
        
        print(f"✅ Generated flow_category_cross_analysis.png")
    else:
        print("❌ Insufficient data for cross analysis visualization")
    
    # Save the cross-tabulation data
    flow_category_cross.to_csv(OUTPUT_DIR / "flow_category_cross_data.csv")
    flow_category_analysis.to_csv(OUTPUT_DIR / "flow_category_analysis.csv", index=False)
    
    # Return metadata
    metadata = {
        'chart_type': 'transaction_flow',
        'generated_at': datetime.now().isoformat(),
        'source_data': str(DATA_FILE),
        'total_records': len(df),
        'categories_analyzed': len(flow_category_cross),
        'top_categories_shown': len(top_categories),
        'total_volume_billions': float(df['abs_volume'].sum() / 1e9)
    }
    
    return metadata

def generate_geographic_chart() -> dict:
    """Generate the geographic analysis chart."""
    
    print("🗺️ Generating Geographic Analysis")
    print("=" * 60)
    
    # Load data
    print(f"📁 Loading data from: {DATA_FILE}")
    df = pd.read_parquet(DATA_FILE)
    
    # Exclude non-analytical columns
    excluded_cols = ['latitude', 'longitude', 'country_name']
    df = df[[col for col in df.columns if col not in excluded_cols]].copy()
    df = df.dropna(subset=['scheduled_quantity'])
    df['abs_volume'] = df['scheduled_quantity'].abs()
    
    print(f"📊 Dataset: {len(df):,} records")
    
    # State-level analysis - exact copy from original
    state_analysis = df.groupby('state_abb').agg({
        'abs_volume': ['sum', 'mean', 'count'],
        'pipeline_name': 'nunique',
        'loc_name': 'nunique',
        'rec_del_sign': lambda x: (x == 1).sum() - (x == -1).sum()
    }).round(2)
    
    state_analysis.columns = ['total_volume', 'mean_volume', 'transaction_count', 'unique_pipelines', 'unique_locations', 'net_flow']
    state_analysis['flow_type'] = state_analysis['net_flow'].apply(
        lambda x: 'Net Exporter' if x > 0 else 'Net Importer' if x < 0 else 'Balanced'
    )
    
    print(f"📊 Top states by volume:")
    top_10_states = state_analysis.nlargest(10, 'total_volume')
    for i, (state, row) in enumerate(top_10_states.iterrows(), 1):
        print(f"  {i:2d}. {state} - {row['total_volume']/1e9:.1f}B volume, {row['unique_pipelines']} pipelines, {row['flow_type']}")
    
    # Create the 2x2 visualization - exact copy from original
    fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(15, 10))
    
    # Top states by volume
    top_15_states = state_analysis.nlargest(15, 'total_volume')
    bars1 = ax1.barh(range(len(top_15_states)), top_15_states['total_volume'], alpha=0.7)
    ax1.set_yticks(range(len(top_15_states)))
    ax1.set_yticklabels(top_15_states.index)
    ax1.set_xlabel('Total Volume')
    ax1.set_title('Top 15 States by Volume')
    ax1.invert_yaxis()
    
    # Regional distribution
    region_mapping = {
        'TX': 'Southwest', 'LA': 'Southwest', 'OK': 'Southwest', 'AR': 'Southwest',
        'PA': 'Northeast', 'NY': 'Northeast', 'NJ': 'Northeast', 'CT': 'Northeast', 
        'MA': 'Northeast', 'ME': 'Northeast', 'VT': 'Northeast', 'NH': 'Northeast', 'RI': 'Northeast',
        'CA': 'West', 'WA': 'West', 'OR': 'West', 'NV': 'West', 'ID': 'West', 'UT': 'West', 
        'AZ': 'West', 'CO': 'West', 'WY': 'West', 'MT': 'West',
        'IL': 'Midwest', 'IN': 'Midwest', 'OH': 'Midwest', 'MI': 'Midwest', 'WI': 'Midwest',
        'MN': 'Midwest', 'IA': 'Midwest', 'MO': 'Midwest', 'ND': 'Midwest', 'SD': 'Midwest',
        'NE': 'Midwest', 'KS': 'Midwest',
        'FL': 'Southeast', 'GA': 'Southeast', 'NC': 'Southeast', 'SC': 'Southeast', 'VA': 'Southeast',
        'WV': 'Southeast', 'KY': 'Southeast', 'TN': 'Southeast', 'AL': 'Southeast', 'MS': 'Southeast'
    }
    
    state_analysis['region'] = state_analysis.index.map(region_mapping).fillna('Other')
    regional_volume = state_analysis.groupby('region')['total_volume'].sum().sort_values(ascending=False)
    
    # Only show regions with data
    regional_volume_nonzero = regional_volume[regional_volume > 0]
    
    ax2.pie(regional_volume_nonzero.values, labels=regional_volume_nonzero.index, autopct='%1.1f%%', startangle=90)
    ax2.set_title('Regional Volume Distribution')
    
    # Pipeline infrastructure scatter plot
    ax3.scatter(state_analysis['unique_locations'], state_analysis['unique_pipelines'], 
               s=state_analysis['total_volume']/1e9, alpha=0.6)
    ax3.set_xlabel('Number of Locations')
    ax3.set_ylabel('Number of Pipelines')
    ax3.set_title('Infrastructure Distribution by State\n(Size = Volume in Billions)')
    
    # Flow balance distribution
    flow_counts = state_analysis['flow_type'].value_counts()
    ax4.bar(flow_counts.index, flow_counts.values, alpha=0.7, edgecolor='black')
    ax4.set_xlabel('Flow Type')
    ax4.set_ylabel('Number of States')
    ax4.set_title('State Flow Balance Distribution')
    
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "geographic_analysis.png", dpi=150, bbox_inches='tight')
    plt.close()
    
    print(f"✅ Generated geographic_analysis.png")
    
    # Save detailed analysis data
    state_analysis.to_csv(OUTPUT_DIR / "state_geographic_analysis.csv")
    regional_volume.to_csv(OUTPUT_DIR / "regional_volume_analysis.csv")
    
    # Save flow type breakdown
    flow_type_breakdown = state_analysis.groupby('flow_type').agg({
        'total_volume': ['sum', 'count'],
        'unique_pipelines': 'sum',
        'unique_locations': 'sum'
    })
    flow_type_breakdown.to_csv(OUTPUT_DIR / "flow_type_breakdown.csv")
    
    # Return metadata
    metadata = {
        'chart_type': 'geographic',
        'generated_at': datetime.now().isoformat(),
        'source_data': str(DATA_FILE),
        'total_records': len(df),
        'unique_states': int(df['state_abb'].nunique()),
        'top_state': top_15_states.index[0] if len(top_15_states) > 0 else None,
        'top_state_volume_billions': float(top_15_states.iloc[0]['total_volume'] / 1e9) if len(top_15_states) > 0 else 0,
        'total_volume_billions': float(df['abs_volume'].sum() / 1e9),
        'regional_distribution': regional_volume.to_dict(),
        'flow_type_counts': flow_counts.to_dict()
    }
    
    return metadata

def generate_all_analysis_charts():
    """Main function: Generate all analysis charts."""
    
    print("📊 Generating All Analysis Charts")
    print("=" * 60)
    
    print("\n🎯 Creating 2 Analysis Charts:")
    
    # 1. Transaction flow chart
    transaction_metadata = generate_transaction_flow_chart()
    
    print() # Add spacing
    
    # 2. Geographic chart  
    geographic_metadata = generate_geographic_chart()
    
    # Combined metadata
    combined_metadata = {
        'generated_at': datetime.now().isoformat(),
        'source_data': str(DATA_FILE),
        'charts_generated': 2,
        'transaction_flow': transaction_metadata,
        'geographic': geographic_metadata
    }
    
    with open(OUTPUT_DIR / "metadata.json", 'w') as f:
        json.dump(combined_metadata, f, indent=2)
    
    print("\n📊 Generated Charts:")
    print("   1. flow_category_cross_analysis.png (Transaction flow)")
    print("   2. geographic_analysis.png (Geographic distribution)")
    
    print(f"\n📁 Results saved to: {OUTPUT_DIR}")
    
    return combined_metadata

if __name__ == "__main__":
    generate_all_analysis_charts()
