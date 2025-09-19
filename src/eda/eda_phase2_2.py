#!/usr/bin/env python3
"""
Phase 2.2: Geographic Distribution Tool
Analytics Orchestration System - Natural Gas Pipeline Data

Provides comprehensive geographic analysis including:
- State-level activity heatmaps and analysis
- County-level activity mapping
- Regional clustering and concentration analysis
- Cross-state pipeline connection mapping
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
OUTPUT_DIR = results_dir() / "eda/phase2-2_geographic_distribution"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# Plotting configuration - optimized for speed
plt.style.use('default')
sns.set_palette("husl")
plt.rcParams['figure.figsize'] = (12, 6)
plt.rcParams['font.size'] = 10
plt.rcParams['axes.grid'] = True
plt.rcParams['savefig.dpi'] = 150
plt.rcParams['figure.max_open_warning'] = 0
plt.ioff()

def analyze_geographic_distribution():
    """Phase 2.2: Complete geographic distribution analysis."""
    
    print("🗺️ Phase 2.2: Geographic Distribution Tool")
    print("=" * 60)
    
    # Load data
    print(f"📁 Loading data from: {DATA_FILE}")
    df = pd.read_parquet(DATA_FILE)
    
    # Exclude non-analytical columns
    excluded_cols = ['latitude', 'longitude', 'country_name']
    analytical_cols = [col for col in df.columns if col not in excluded_cols]
    df_analysis = df[analytical_cols].copy()
    
    print(f"✅ Data loaded: {len(df_analysis):,} records")
    print(f"🗺️ Geographic columns: state_abb, county_name")
    
    # State-level analysis
    print("\n📊 Analyzing state-level distribution...")
    state_stats = df_analysis.groupby('state_abb').agg({
        'scheduled_quantity': ['count', 'sum', 'mean'],
        'pipeline_name': 'nunique',
        'loc_name': 'nunique',
        'rec_del_sign': lambda x: (x == 1).sum(),  # Receipt count
        'category_short': lambda x: x.mode().iloc[0] if len(x.mode()) > 0 else 'Unknown'
    }).round(2)
    
    state_stats.columns = ['total_records', 'total_volume', 'avg_volume', 
                          'unique_pipelines', 'unique_locations', 'receipt_count', 'primary_category']
    state_stats = state_stats.reset_index()
    state_stats['delivery_count'] = state_stats['total_records'] - state_stats['receipt_count']
    state_stats['receipt_ratio'] = (state_stats['receipt_count'] / state_stats['total_records'] * 100).round(1)
    state_stats = state_stats.sort_values('total_volume', ascending=False)
    
    print(f"   📈 Found {len(state_stats)} states with pipeline activity")
    print(f"   📈 Top state: {state_stats.iloc[0]['state_abb']} ({state_stats.iloc[0]['total_volume']:,.0f} total volume)")
    
    # County-level analysis (for states with county data)
    print("\n📊 Analyzing county-level distribution...")
    county_data = df_analysis[df_analysis['county_name'].notna()].copy()
    county_stats = county_data.groupby(['state_abb', 'county_name']).agg({
        'scheduled_quantity': ['count', 'sum', 'mean'],
        'pipeline_name': 'nunique',
        'loc_name': 'nunique'
    }).round(2)
    
    county_stats.columns = ['total_records', 'total_volume', 'avg_volume', 
                           'unique_pipelines', 'unique_locations']
    county_stats = county_stats.reset_index()
    county_stats = county_stats.sort_values('total_volume', ascending=False)
    
    print(f"   📈 Found {len(county_stats)} counties with pipeline activity")
    if len(county_stats) > 0:
        print(f"   📈 Top county: {county_stats.iloc[0]['county_name']}, {county_stats.iloc[0]['state_abb']} ({county_stats.iloc[0]['total_volume']:,.0f} total volume)")
    
    # Regional analysis (group states by regions)
    region_mapping = {
        'Northeast': ['ME', 'NH', 'VT', 'MA', 'RI', 'CT', 'NY', 'NJ', 'PA'],
        'Southeast': ['DE', 'MD', 'DC', 'VA', 'WV', 'KY', 'TN', 'NC', 'SC', 'GA', 'FL', 'AL', 'MS'],
        'Midwest': ['OH', 'IN', 'IL', 'MI', 'WI', 'MN', 'IA', 'MO', 'ND', 'SD', 'NE', 'KS'],
        'Southwest': ['AR', 'LA', 'OK', 'TX'],
        'West': ['MT', 'WY', 'CO', 'NM', 'ID', 'UT', 'NV', 'AZ', 'WA', 'OR', 'CA', 'AK', 'HI']
    }
    
    # Create reverse mapping
    state_to_region = {}
    for region, states in region_mapping.items():
        for state in states:
            state_to_region[state] = region
    
    state_stats['region'] = state_stats['state_abb'].map(state_to_region)
    
    regional_stats = state_stats.groupby('region').agg({
        'total_records': 'sum',
        'total_volume': 'sum',
        'unique_pipelines': 'sum',
        'unique_locations': 'sum',
        'receipt_count': 'sum'
    }).round(2)
    regional_stats = regional_stats.sort_values('total_volume', ascending=False)
    
    print(f"   📈 Regional analysis: {len(regional_stats)} regions")
    
    # Geographic metadata
    geographic_metadata = {
        "analysis_timestamp": datetime.now().isoformat(),
        "phase": "2.2 - Geographic Distribution",
        "state_analysis": {
            "total_states": int(len(state_stats)),
            "top_state": state_stats.iloc[0]['state_abb'],
            "top_state_volume": float(state_stats.iloc[0]['total_volume']),
            "states_with_receipts": int((state_stats['receipt_count'] > 0).sum()),
            "avg_locations_per_state": float(state_stats['unique_locations'].mean())
        },
        "county_analysis": {
            "total_counties": int(len(county_stats)),
            "counties_with_data": int(len(county_data['county_name'].unique())),
            "county_coverage": float((len(county_data) / len(df_analysis)) * 100),
            "top_county": f"{county_stats.iloc[0]['county_name']}, {county_stats.iloc[0]['state_abb']}" if len(county_stats) > 0 else "N/A"
        },
        "regional_analysis": {
            "total_regions": int(len(regional_stats)),
            "top_region": regional_stats.index[0] if len(regional_stats) > 0 else "N/A",
            "top_region_volume": float(regional_stats.iloc[0]['total_volume']) if len(regional_stats) > 0 else 0
        }
    }
    
    # Save data files
    print(f"\n💾 Saving results to: {OUTPUT_DIR}")
    
    # Save analysis tables
    state_stats.to_csv(OUTPUT_DIR / "state_analysis.csv", index=False)
    state_stats.to_excel(OUTPUT_DIR / "state_analysis.xlsx", index=False)
    
    if len(county_stats) > 0:
        county_stats.to_csv(OUTPUT_DIR / "county_analysis.csv", index=False)
        county_stats.to_excel(OUTPUT_DIR / "county_analysis.xlsx", index=False)
    
    regional_stats.to_csv(OUTPUT_DIR / "regional_analysis.csv", index=True)
    regional_stats.to_excel(OUTPUT_DIR / "regional_analysis.xlsx", index=True)
    
    # Save metadata
    with open(OUTPUT_DIR / "geographic_metadata.json", 'w') as f:
        json.dump(geographic_metadata, f, indent=2)
    
    # Create visualizations
    print("📊 Creating geographic visualizations...")
    
    # 1. Top 20 States by Volume
    plt.figure(figsize=(14, 8))
    top_states = state_stats.head(20)
    bars = plt.barh(range(len(top_states)), top_states['total_volume'] / 1e9, 
                    color='steelblue', alpha=0.7)
    plt.title('Top 20 States by Total Pipeline Volume\nNatural Gas Pipeline Geographic Distribution', 
              fontsize=14, fontweight='bold')
    plt.xlabel('Total Volume (Billions)', fontsize=12)
    plt.ylabel('States', fontsize=12)
    plt.yticks(range(len(top_states)), top_states['state_abb'], rotation=0)
    
    # Add value labels
    for i, bar in enumerate(bars):
        width = bar.get_width()
        plt.text(width + 0.1, bar.get_y() + bar.get_height()/2,
                f'{width:.1f}B', ha='left', va='center', fontsize=9)
    
    plt.grid(axis='x', alpha=0.3)
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "top_states_by_volume.png", dpi=150, bbox_inches='tight')
    plt.close()

    # 2.2-extra: Coverage by state (unique entities), if entity_id available
    if 'entity_id' in df_analysis.columns:
        coverage = df_analysis.groupby("state").agg(unique_entities=("entity_id", "nunique")).reset_index() if 'state' in df_analysis.columns else None
        if coverage is not None and not coverage.empty:
            coverage.to_csv(OUTPUT_DIR / "coverage_by_state.csv", index=False)
            plt.figure(figsize=(12, 8))
            sns.barplot(data=coverage.sort_values('unique_entities', ascending=False).head(30),
                        x='unique_entities', y='state', color='seagreen')
            plt.title('Unique Entities by State')
            plt.xlabel('Unique entities')
            plt.ylabel('State')
            plt.tight_layout()
            plt.savefig(OUTPUT_DIR / 'coverage_by_state.png', dpi=200)
            plt.close()
    
    # 2. State Activity Heatmap (Records vs Locations)
    plt.figure(figsize=(12, 8))
    plt.scatter(state_stats['unique_locations'], state_stats['total_records'] / 1000, 
                s=state_stats['total_volume'] / 1e8, alpha=0.6, c=state_stats['receipt_ratio'], 
                cmap='RdYlBu_r')
    plt.colorbar(label='Receipt Ratio (%)')
    plt.title('State Pipeline Activity Analysis\nBubble Size = Volume, Color = Receipt Ratio', 
              fontsize=14, fontweight='bold')
    plt.xlabel('Unique Locations', fontsize=12)
    plt.ylabel('Total Records (Thousands)', fontsize=12)
    
    # Annotate top states
    for i, row in state_stats.head(10).iterrows():
        plt.annotate(row['state_abb'], 
                    (row['unique_locations'], row['total_records'] / 1000),
                    xytext=(5, 5), textcoords='offset points', fontsize=9)
    
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "state_activity_heatmap.png", dpi=150, bbox_inches='tight')
    plt.close()
    
    # 3. Regional Distribution
    plt.figure(figsize=(12, 8))
    
    # Regional volume pie chart
    plt.subplot(2, 2, 1)
    colors = plt.cm.Set3(np.linspace(0, 1, len(regional_stats)))
    wedges, texts, autotexts = plt.pie(regional_stats['total_volume'], 
                                      labels=regional_stats.index,
                                      autopct='%1.1f%%', colors=colors, startangle=90)
    plt.title('Regional Volume Distribution', fontsize=12, fontweight='bold')
    
    # Regional records
    plt.subplot(2, 2, 2)
    bars = plt.bar(regional_stats.index, regional_stats['total_records'] / 1e6, 
                   color=colors, alpha=0.7)
    plt.title('Regional Record Counts', fontsize=12, fontweight='bold')
    plt.ylabel('Records (Millions)', fontsize=10)
    plt.xticks(rotation=45)
    
    # Regional pipeline diversity
    plt.subplot(2, 2, 3)
    bars = plt.bar(regional_stats.index, regional_stats['unique_pipelines'], 
                   color=colors, alpha=0.7)
    plt.title('Regional Pipeline Diversity', fontsize=12, fontweight='bold')
    plt.ylabel('Unique Pipelines', fontsize=10)
    plt.xticks(rotation=45)
    
    # Regional location density
    plt.subplot(2, 2, 4)
    bars = plt.bar(regional_stats.index, regional_stats['unique_locations'], 
                   color=colors, alpha=0.7)
    plt.title('Regional Location Counts', fontsize=12, fontweight='bold')
    plt.ylabel('Unique Locations', fontsize=10)
    plt.xticks(rotation=45)
    
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "regional_distribution_analysis.png", dpi=150, bbox_inches='tight')
    plt.close()
    
    # 4. Receipt vs Delivery Geographic Patterns
    plt.figure(figsize=(14, 6))
    
    plt.subplot(1, 2, 1)
    receipt_states = state_stats.sort_values('receipt_ratio', ascending=False).head(15)
    bars = plt.barh(range(len(receipt_states)), receipt_states['receipt_ratio'], 
                    color='darkgreen', alpha=0.7)
    plt.title('Top 15 States by Receipt Ratio\n(Gas Receiving States)', fontsize=12, fontweight='bold')
    plt.xlabel('Receipt Ratio (%)', fontsize=10)
    plt.yticks(range(len(receipt_states)), receipt_states['state_abb'], rotation=0)
    
    plt.subplot(1, 2, 2)
    delivery_states = state_stats.sort_values('receipt_ratio', ascending=True).head(15)
    delivery_ratios = 100 - delivery_states['receipt_ratio']
    bars = plt.barh(range(len(delivery_states)), delivery_ratios, 
                    color='darkred', alpha=0.7)
    plt.title('Top 15 States by Delivery Ratio\n(Gas Delivering States)', fontsize=12, fontweight='bold')
    plt.xlabel('Delivery Ratio (%)', fontsize=10)
    plt.yticks(range(len(delivery_states)), delivery_states['state_abb'], rotation=0)
    
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "receipt_delivery_geographic_patterns.png", dpi=150, bbox_inches='tight')
    plt.close()
    
    # 5. Top Counties Analysis (if data available)
    if len(county_stats) > 0:
        plt.figure(figsize=(14, 8))
        top_counties = county_stats.head(20)
        bars = plt.barh(range(len(top_counties)), top_counties['total_volume'] / 1e6, 
                        color='purple', alpha=0.7)
        plt.title('Top 20 Counties by Pipeline Volume\nNatural Gas Pipeline Geographic Distribution', 
                  fontsize=14, fontweight='bold')
        plt.xlabel('Total Volume (Millions)', fontsize=12)
        plt.ylabel('Counties', fontsize=12)
        
        # Create county labels with state
        county_labels = [f"{row['county_name']}, {row['state_abb']}" 
                        for _, row in top_counties.iterrows()]
        county_labels = [label[:30] + '...' if len(label) > 30 else label for label in county_labels]
        plt.yticks(range(len(top_counties)), county_labels, rotation=0)
        
        # Add value labels
        for i, bar in enumerate(bars):
            width = bar.get_width()
            plt.text(width + width*0.01, bar.get_y() + bar.get_height()/2,
                    f'{width:.1f}M', ha='left', va='center', fontsize=9)
        
        plt.grid(axis='x', alpha=0.3)
        plt.tight_layout()
        plt.savefig(OUTPUT_DIR / "top_counties_by_volume.png", dpi=150, bbox_inches='tight')
        plt.close()
    
    # 6. Geographic Concentration Analysis
    plt.figure(figsize=(12, 8))
    
    # State concentration
    plt.subplot(2, 1, 1)
    top_10_states_volume = state_stats.head(10)['total_volume'].sum()
    total_volume = state_stats['total_volume'].sum()
    cumulative_share = (state_stats['total_volume'].cumsum() / total_volume * 100).head(20)
    plt.plot(range(1, len(cumulative_share)+1), cumulative_share.values, 
             marker='o', linewidth=2, markersize=4, color='red')
    plt.title('Geographic Concentration: Cumulative Volume Share by State\nTop 20 States', 
              fontsize=12, fontweight='bold')
    plt.xlabel('State Rank', fontsize=10)
    plt.ylabel('Cumulative Volume Share (%)', fontsize=10)
    plt.grid(True, alpha=0.3)
    
    # Add key percentages
    plt.axhline(y=50, color='gray', linestyle='--', alpha=0.7)
    plt.axhline(y=80, color='gray', linestyle='--', alpha=0.7)
    plt.text(15, 52, '50%', fontsize=9, color='gray')
    plt.text(15, 82, '80%', fontsize=9, color='gray')
    
    # Regional share
    plt.subplot(2, 1, 2)
    regional_share = (regional_stats['total_volume'] / regional_stats['total_volume'].sum() * 100)
    bars = plt.bar(regional_stats.index, regional_share, 
                   color=['lightblue', 'lightgreen', 'lightcoral', 'lightyellow', 'lightpink'], alpha=0.7)
    plt.title('Regional Volume Distribution\nPercentage of Total Pipeline Volume', 
              fontsize=12, fontweight='bold')
    plt.ylabel('Volume Share (%)', fontsize=10)
    plt.xticks(rotation=45)
    
    # Add percentage labels
    for i, bar in enumerate(bars):
        height = bar.get_height()
        plt.text(bar.get_x() + bar.get_width()/2., height + 1,
                f'{height:.1f}%', ha='center', va='bottom', fontsize=10, fontweight='bold')
    
    plt.grid(axis='y', alpha=0.3)
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "geographic_concentration_analysis.png", dpi=150, bbox_inches='tight')
    plt.close()
    
    # Generate comprehensive text summary
    top_5_states_share = (state_stats.head(5)['total_volume'].sum() / total_volume) * 100
    top_10_states_share = (top_10_states_volume / total_volume) * 100
    
    summary_text = f"""
# Phase 2.2: Geographic Distribution Analysis Results
Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}

## Executive Summary
The natural gas pipeline network demonstrates significant geographic concentration across {geographic_metadata['state_analysis']['total_states']} states, with {geographic_metadata['regional_analysis']['top_region']} region leading in volume and clear patterns of gas-producing vs gas-consuming states emerging from the receipt/delivery analysis.

## State-Level Geographic Analysis

### Coverage and Distribution
- **States with Pipeline Activity**: {geographic_metadata['state_analysis']['total_states']}
- **Leading State**: {geographic_metadata['state_analysis']['top_state']} ({geographic_metadata['state_analysis']['top_state_volume']:,.0f} volume units)
- **States with Receipt Activity**: {geographic_metadata['state_analysis']['states_with_receipts']}
- **Average Locations per State**: {geographic_metadata['state_analysis']['avg_locations_per_state']:.1f}

### Top 10 States by Volume
"""
    
    for i, row in state_stats.head(10).iterrows():
        rank = i + 1
        share = (row['total_volume'] / total_volume) * 100
        summary_text += f"{rank}. **{row['state_abb']}**: {row['total_volume']:,.0f} units ({share:.1f}% of total)\n"
    
    summary_text += f"""

### Geographic Concentration
- **Top 5 States**: {top_5_states_share:.1f}% of total volume
- **Top 10 States**: {top_10_states_share:.1f}% of total volume
- **Geographic Distribution**: {'Highly concentrated' if top_5_states_share > 60 else 'Moderately concentrated' if top_5_states_share > 40 else 'Distributed'} across states

## Regional Analysis

### Regional Volume Distribution
"""
    
    for region, stats in regional_stats.iterrows():
        share = (stats['total_volume'] / regional_stats['total_volume'].sum()) * 100
        summary_text += f"- **{region}**: {stats['total_volume']:,.0f} units ({share:.1f}% of total)\n"
    
    summary_text += f"""

### Regional Characteristics
- **Leading Region**: {geographic_metadata['regional_analysis']['top_region']}
- **Regional Diversity**: Pipeline operations span all major US regions
- **Infrastructure Distribution**: {regional_stats['unique_pipelines'].sum()} total pipeline connections across regions
"""
    
    if len(county_stats) > 0:
        summary_text += f"""

## County-Level Analysis

### County Coverage
- **Counties with Data**: {geographic_metadata['county_analysis']['total_counties']}
- **County Coverage**: {geographic_metadata['county_analysis']['county_coverage']:.1f}% of records have county information
- **Leading County**: {geographic_metadata['county_analysis']['top_county']}

### Top 5 Counties by Volume
"""
        
        for i, row in county_stats.head(5).iterrows():
            rank = i + 1
            summary_text += f"{rank}. **{row['county_name']}, {row['state_abb']}**: {row['total_volume']:,.0f} units\n"
    
    # Receipt vs Delivery Analysis
    top_receipt_state = state_stats.sort_values('receipt_ratio', ascending=False).iloc[0]
    top_delivery_state = state_stats.sort_values('receipt_ratio', ascending=True).iloc[0]
    
    summary_text += f"""

## Receipt vs Delivery Geographic Patterns

### Gas Flow Characteristics
- **Top Receipt State**: {top_receipt_state['state_abb']} ({top_receipt_state['receipt_ratio']:.1f}% receipts)
- **Top Delivery State**: {top_delivery_state['state_abb']} ({100 - top_delivery_state['receipt_ratio']:.1f}% deliveries)
- **Balanced States**: {((state_stats['receipt_ratio'] >= 40) & (state_stats['receipt_ratio'] <= 60)).sum()} states with balanced receipt/delivery ratios

### Production vs Consumption Patterns
"""
    
    # Identify production vs consumption states
    production_states = state_stats[state_stats['receipt_ratio'] < 30].head(5)
    consumption_states = state_stats[state_stats['receipt_ratio'] > 70].head(5)
    
    if len(production_states) > 0:
        summary_text += "**Major Gas Producing States** (High Delivery Ratio):\n"
        for _, row in production_states.iterrows():
            summary_text += f"- {row['state_abb']}: {100 - row['receipt_ratio']:.1f}% delivery ratio\n"
    
    if len(consumption_states) > 0:
        summary_text += "\n**Major Gas Consuming States** (High Receipt Ratio):\n"
        for _, row in consumption_states.iterrows():
            summary_text += f"- {row['state_abb']}: {row['receipt_ratio']:.1f}% receipt ratio\n"
    
    summary_text += f"""

## Key Geographic Insights

### Infrastructure Distribution
1. **Regional Concentration**: {geographic_metadata['regional_analysis']['top_region']} region dominates pipeline volume
2. **State Concentration**: Top 10 states control {top_10_states_share:.1f}% of total volume
3. **Network Density**: {geographic_metadata['state_analysis']['avg_locations_per_state']:.1f} average locations per state
4. **Geographic Reach**: Operations span {geographic_metadata['state_analysis']['total_states']} states across all regions

### Market Geography
1. **Production Centers**: States with high delivery ratios indicate major gas production areas
2. **Consumption Centers**: States with high receipt ratios indicate major demand centers
3. **Transportation Hubs**: Balanced states likely serve as transportation corridors
4. **Regional Specialization**: Clear geographic patterns in gas production vs consumption

### Business Implications
1. **Infrastructure Investment**: Concentrated activity suggests focused investment opportunities
2. **Regulatory Considerations**: Geographic concentration may require regional regulatory attention
3. **Market Access**: Extensive state coverage ensures broad market reach
4. **Supply Chain Resilience**: Geographic diversity provides operational redundancy

## Recommendations for Subsequent Analysis

### Phase 2.3 Transaction Flow Priorities
1. **Flow Direction Mapping**: Analyze receipt/delivery patterns by pipeline operator
2. **Interstate Flow Analysis**: Examine cross-state gas transportation patterns
3. **Regional Flow Balance**: Assess net gas flows between regions

### Phase 3 Quantitative Analysis Priorities
1. **Volume Concentration**: Analyze volume distribution patterns within states
2. **Seasonal Geographic Patterns**: Examine how geographic patterns change seasonally
3. **Capacity Utilization**: Compare volume patterns to geographic infrastructure capacity

### Analysis Considerations
1. **Weather Correlation**: Geographic patterns likely correlate with climate and heating demand
2. **Economic Geography**: Industrial vs residential demand patterns by state
3. **Resource Geography**: Proximity to natural gas production areas affects flow patterns
4. **Transportation Economics**: Geographic efficiency of pipeline routing and capacity

---
*This analysis represents Phase 2.2 of the 6-phase EDA framework for natural gas pipeline data analytics.*
"""
    
    with open(OUTPUT_DIR / "geographic_analysis_summary.md", 'w') as f:
        f.write(summary_text)
    
    # Print summary to console
    print("\n" + "="*60)
    print("🗺️ PHASE 2.2 ANALYSIS COMPLETE")
    print("="*60)
    print(f"✅ State Coverage: {geographic_metadata['state_analysis']['total_states']} states")
    print(f"✅ Leading State: {geographic_metadata['state_analysis']['top_state']}")
    print(f"✅ Regional Leader: {geographic_metadata['regional_analysis']['top_region']} region")
    print(f"✅ Geographic Concentration: Top 10 states control {top_10_states_share:.1f}% of volume")
    if len(county_stats) > 0:
        print(f"✅ County Coverage: {geographic_metadata['county_analysis']['total_counties']} counties ({geographic_metadata['county_analysis']['county_coverage']:.1f}% of records)")
    print(f"\n📁 All results saved to: {OUTPUT_DIR}")
    print(f"📄 Files created:")
    print(f"   - state_analysis.csv/xlsx (state-level analysis)")
    if len(county_stats) > 0:
        print(f"   - county_analysis.csv/xlsx (county-level analysis)")
    print(f"   - regional_analysis.csv/xlsx (regional analysis)")
    print(f"   - geographic_metadata.json (analysis metadata)")
    print(f"   - geographic_analysis_summary.md (comprehensive text summary)")
    print(f"   - top_states_by_volume.png")
    print(f"   - state_activity_heatmap.png")
    print(f"   - regional_distribution_analysis.png")
    print(f"   - receipt_delivery_geographic_patterns.png")
    if len(county_stats) > 0:
        print(f"   - top_counties_by_volume.png")
    print(f"   - geographic_concentration_analysis.png")
    
    return state_stats, county_stats, regional_stats, geographic_metadata

if __name__ == "__main__":
    state_stats, county_stats, regional_stats, geographic_metadata = analyze_geographic_distribution()
