#!/usr/bin/env python3
"""
Phase 6.1: Geographic Visualizations Tool
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
from src.utils.paths import get_repo_root, results_dir, get_canonical_data_file
import json
from datetime import datetime
import warnings
warnings.filterwarnings('ignore')

DATA_FILE = get_canonical_data_file()
OUTPUT_DIR = results_dir() / "eda/phase6-1_geographic_visualizations"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

plt.style.use('default')
plt.rcParams['figure.figsize'] = (15, 10)
plt.rcParams['savefig.dpi'] = 150
plt.ioff()

def create_geographic_visualizations():
    print("🗺️ Phase 6.1: Geographic Visualizations Tool")
    print("=" * 60)
    
    df = pd.read_parquet(DATA_FILE)
    excluded_cols = ['latitude', 'longitude', 'country_name']
    df = df[[col for col in df.columns if col not in excluded_cols]].copy()
    df = df.dropna(subset=['scheduled_quantity'])
    df['abs_volume'] = df['scheduled_quantity'].abs()
    
    print(f"📊 Dataset: {len(df):,} records")
    
    # State-level analysis
    state_analysis = df.groupby('state_abb').agg({
        'abs_volume': ['sum', 'mean', 'count'],
        'pipeline_name': 'nunique',
        'loc_name': 'nunique',
        'rec_del_sign': lambda x: (x == 1).sum() - (x == -1).sum()
    }).round(2)
    
    state_analysis.columns = ['total_volume', 'mean_volume', 'transaction_count', 'unique_pipelines', 'unique_locations', 'net_flow']
    state_analysis['flow_type'] = state_analysis['net_flow'].apply(lambda x: 'Net Exporter' if x > 0 else 'Net Importer' if x < 0 else 'Balanced')
    
    state_analysis.to_csv(OUTPUT_DIR / "state_geographic_analysis.csv")
    state_analysis.to_excel(OUTPUT_DIR / "state_geographic_analysis.xlsx")
    
    # Create visualizations
    fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(15, 12))
    
    # Top states by volume
    top_15_states = state_analysis.nlargest(15, 'total_volume')
    bars1 = ax1.barh(range(len(top_15_states)), top_15_states['total_volume'], alpha=0.7)
    ax1.set_yticks(range(len(top_15_states)))
    ax1.set_yticklabels(top_15_states.index)
    ax1.set_xlabel('Total Volume')
    ax1.set_title('Top 15 States by Volume')
    
    # Regional distribution
    region_mapping = {
        'TX': 'Southwest', 'LA': 'Southwest', 'OK': 'Southwest', 'AR': 'Southwest',
        'PA': 'Northeast', 'NY': 'Northeast', 'NJ': 'Northeast', 'CT': 'Northeast',
        'CA': 'West', 'WA': 'West', 'OR': 'West', 'NV': 'West',
        'IL': 'Midwest', 'IN': 'Midwest', 'OH': 'Midwest', 'MI': 'Midwest',
        'FL': 'Southeast', 'GA': 'Southeast', 'NC': 'Southeast', 'SC': 'Southeast'
    }
    
    state_analysis['region'] = state_analysis.index.map(region_mapping).fillna('Other')
    regional_volume = state_analysis.groupby('region')['total_volume'].sum().sort_values(ascending=False)
    
    ax2.pie(regional_volume.values, labels=regional_volume.index, autopct='%1.1f%%', startangle=90)
    ax2.set_title('Regional Volume Distribution')
    
    # Pipeline infrastructure
    ax3.scatter(state_analysis['unique_locations'], state_analysis['unique_pipelines'], 
               s=state_analysis['total_volume']/1e9, alpha=0.6)
    ax3.set_xlabel('Number of Locations')
    ax3.set_ylabel('Number of Pipelines')
    ax3.set_title('Infrastructure Distribution by State')
    
    # Flow balance
    flow_counts = state_analysis['flow_type'].value_counts()
    ax4.bar(flow_counts.index, flow_counts.values, alpha=0.7, edgecolor='black')
    ax4.set_xlabel('Flow Type')
    ax4.set_ylabel('Number of States')
    ax4.set_title('State Flow Balance Distribution')
    
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "geographic_analysis.png", dpi=150, bbox_inches='tight')
    plt.close()
    
    # Save results
    results = {
        'total_states': len(state_analysis),
        'top_volume_state': state_analysis['total_volume'].idxmax(),
        'most_connected_state': state_analysis['unique_pipelines'].idxmax(),
        'net_exporters': len(state_analysis[state_analysis['flow_type'] == 'Net Exporter']),
        'net_importers': len(state_analysis[state_analysis['flow_type'] == 'Net Importer'])
    }
    
    with open(OUTPUT_DIR / "geographic_results.json", 'w') as f:
        json.dump(results, f, indent=2, default=str)
    
    summary = f"""# Phase 6.1: Geographic Visualizations Summary

## Key Findings
- **Total States**: {results['total_states']}
- **Top Volume State**: {results['top_volume_state']}
- **Most Connected**: {results['most_connected_state']}
- **Net Exporters**: {results['net_exporters']} states
- **Net Importers**: {results['net_importers']} states

## Files Generated
- geographic_analysis.png - Geographic analysis charts
- state_geographic_analysis.csv/xlsx - State-level data
- geographic_results.json - Analysis results
"""
    
    with open(OUTPUT_DIR / "geographic_summary.md", 'w') as f:
        f.write(summary)
    
    print(f"✅ Phase 6.1 Complete! Results saved to: {OUTPUT_DIR}")
    return results

if __name__ == "__main__":
    create_geographic_visualizations()
