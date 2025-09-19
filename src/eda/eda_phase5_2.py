#!/usr/bin/env python3
"""
Phase 5.2: Market Structure Analysis Tool
Analytics Orchestration System - Natural Gas Pipeline Data
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
from src.utils.paths import get_repo_root, results_dir, get_canonical_data_file
import json
from datetime import datetime
import warnings
warnings.filterwarnings('ignore')

# Configuration (canonical-first)
DATA_FILE = get_canonical_data_file()
OUTPUT_DIR = results_dir() / "eda/phase5-2_market_structure"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

plt.style.use('default')
plt.rcParams['figure.figsize'] = (12, 8)
plt.rcParams['savefig.dpi'] = 150
plt.ioff()

def analyze_market_structure():
    print("🏢 Phase 5.2: Market Structure Analysis Tool")
    print("=" * 60)
    
    df = pd.read_parquet(DATA_FILE)
    excluded_cols = ['latitude', 'longitude', 'country_name']
    df = df[[col for col in df.columns if col not in excluded_cols]].copy()
    df = df.dropna(subset=['scheduled_quantity'])
    df['abs_volume'] = df['scheduled_quantity'].abs()
    
    print(f"📊 Dataset: {len(df):,} records")
    
    # HHI Analysis by Region
    region_mapping = {
        'TX': 'Southwest', 'LA': 'Southwest', 'OK': 'Southwest', 'AR': 'Southwest',
        'PA': 'Northeast', 'NY': 'Northeast', 'NJ': 'Northeast', 'CT': 'Northeast',
        'CA': 'West', 'WA': 'West', 'OR': 'West', 'NV': 'West',
        'IL': 'Midwest', 'IN': 'Midwest', 'OH': 'Midwest', 'MI': 'Midwest',
        'FL': 'Southeast', 'GA': 'Southeast', 'NC': 'Southeast', 'SC': 'Southeast'
    }
    
    df['region'] = df['state_abb'].map(region_mapping).fillna('Other')
    
    # Calculate HHI by region
    hhi_results = []
    for region in df['region'].unique():
        region_data = df[df['region'] == region]
        pipeline_shares = region_data.groupby('pipeline_name')['abs_volume'].sum()
        total_volume = pipeline_shares.sum()
        
        if total_volume > 0:
            market_shares = pipeline_shares / total_volume
            hhi = (market_shares ** 2).sum()
            
            hhi_results.append({
                'region': region,
                'hhi_index': hhi,
                'num_pipelines': len(pipeline_shares),
                'total_volume': total_volume,
                'top_pipeline_share': market_shares.max(),
                'market_concentration': 'High' if hhi > 0.25 else 'Moderate' if hhi > 0.15 else 'Low'
            })
    
    hhi_df = pd.DataFrame(hhi_results).sort_values('hhi_index', ascending=False)
    hhi_df.to_csv(OUTPUT_DIR / "market_concentration_analysis.csv", index=False)
    hhi_df.to_excel(OUTPUT_DIR / "market_concentration_analysis.xlsx", index=False)
    
    print(f"   Analyzed {len(hhi_df)} regions")
    print(f"   Most concentrated: {hhi_df.iloc[0]['region']} (HHI: {hhi_df.iloc[0]['hhi_index']:.3f})")
    
    # Competitive landscape
    pipeline_analysis = df.groupby('pipeline_name').agg({
        'abs_volume': 'sum',
        'state_abb': 'nunique',
        'loc_name': 'nunique'
    }).sort_values('abs_volume', ascending=False)
    
    pipeline_analysis['market_share'] = pipeline_analysis['abs_volume'] / pipeline_analysis['abs_volume'].sum()
    pipeline_analysis['cumulative_share'] = pipeline_analysis['market_share'].cumsum()
    
    pipeline_analysis.to_csv(OUTPUT_DIR / "competitive_landscape.csv")
    pipeline_analysis.to_excel(OUTPUT_DIR / "competitive_landscape.xlsx")
    
    # Visualizations
    fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(15, 12))
    
    # HHI by region
    ax1.bar(hhi_df['region'], hhi_df['hhi_index'], alpha=0.7, edgecolor='black')
    ax1.set_xlabel('Region')
    ax1.set_ylabel('HHI Index')
    ax1.set_title('Market Concentration by Region (HHI)')
    ax1.tick_params(axis='x', rotation=45)
    ax1.axhline(y=0.25, color='red', linestyle='--', alpha=0.7, label='High Concentration')
    ax1.axhline(y=0.15, color='orange', linestyle='--', alpha=0.7, label='Moderate Concentration')
    ax1.legend()
    
    # Top 10 pipelines market share
    top_10_pipelines = pipeline_analysis.head(10)
    ax2.barh(range(len(top_10_pipelines)), top_10_pipelines['market_share'] * 100, alpha=0.7)
    ax2.set_yticks(range(len(top_10_pipelines)))
    ax2.set_yticklabels([name[:20] + '...' if len(name) > 20 else name for name in top_10_pipelines.index])
    ax2.set_xlabel('Market Share (%)')
    ax2.set_title('Top 10 Pipelines by Market Share')
    
    # Cumulative market share
    ax3.plot(range(1, len(pipeline_analysis) + 1), pipeline_analysis['cumulative_share'] * 100, marker='o', markersize=2)
    ax3.set_xlabel('Number of Pipelines (Ranked)')
    ax3.set_ylabel('Cumulative Market Share (%)')
    ax3.set_title('Market Share Concentration Curve')
    ax3.grid(True, alpha=0.3)
    
    # Regional volume distribution
    regional_volume = df.groupby('region')['abs_volume'].sum().sort_values(ascending=False)
    ax4.pie(regional_volume.values, labels=regional_volume.index, autopct='%1.1f%%', startangle=90)
    ax4.set_title('Regional Volume Distribution')
    
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "market_structure_analysis.png", dpi=150, bbox_inches='tight')
    plt.close()
    
    # Save results
    results = {
        'hhi_analysis': hhi_df.to_dict('records'),
        'market_leaders': pipeline_analysis.head(10).to_dict('index'),
        'concentration_summary': {
            'most_concentrated_region': hhi_df.iloc[0]['region'],
            'highest_hhi': hhi_df.iloc[0]['hhi_index'],
            'top_pipeline_market_share': pipeline_analysis.iloc[0]['market_share']
        }
    }
    
    with open(OUTPUT_DIR / "market_structure_results.json", 'w') as f:
        json.dump(results, f, indent=2, default=str)
    
    # Summary report
    summary = f"""# Phase 5.2: Market Structure Analysis Summary

## Key Findings
- **Most Concentrated Region**: {hhi_df.iloc[0]['region']} (HHI: {hhi_df.iloc[0]['hhi_index']:.3f})
- **Market Leader**: {pipeline_analysis.index[0]} ({pipeline_analysis.iloc[0]['market_share']*100:.1f}% share)
- **Top 5 Control**: {pipeline_analysis.head(5)['market_share'].sum()*100:.1f}% of market

## Business Implications
- Market concentration varies significantly by region
- Infrastructure investment opportunities in competitive regions
- Regulatory oversight may be needed in highly concentrated areas

## Files Generated
- market_structure_analysis.png - Comprehensive market analysis charts
- market_concentration_analysis.csv/xlsx - Regional HHI analysis
- competitive_landscape.csv/xlsx - Pipeline market positions
- market_structure_results.json - Complete analysis results
"""
    
    with open(OUTPUT_DIR / "market_structure_summary.md", 'w') as f:
        f.write(summary)
    
    print(f"✅ Phase 5.2 Complete! Results saved to: {OUTPUT_DIR}")
    return results

if __name__ == "__main__":
    analyze_market_structure()
