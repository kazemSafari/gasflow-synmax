#!/usr/bin/env python3
"""
Phase 2.1: Infrastructure Mapping Tool
Analytics Orchestration System - Natural Gas Pipeline Data

Provides comprehensive infrastructure analysis including:
- Pipeline operator distribution and rankings
- Location activity analysis (busiest delivery points)
- Network topology and connection analysis
- Infrastructure capacity and utilization patterns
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
OUTPUT_DIR = results_dir() /"eda"/"phase2-1_infrastructure_mapping"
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

def analyze_infrastructure_mapping():
    """Phase 2.1: Complete infrastructure mapping analysis."""
    
    print("🏭 Phase 2.1: Infrastructure Mapping Tool")
    print("=" * 60)
    
    # Load data from fast cache
    print(f"📁 Loading data from: {DATA_FILE}")
    df = pd.read_parquet(DATA_FILE)
    
    # Exclude non-analytical columns
    excluded_cols = ['latitude', 'longitude', 'country_name']
    analytical_cols = [col for col in df.columns if col not in excluded_cols]
    df_analysis = df[analytical_cols].copy()
    
    print(f"✅ Data loaded: {len(df_analysis):,} records")
    print(f"🏭 Infrastructure columns: pipeline_name, loc_name, connecting_pipeline, connecting_entity")
    
    # Pipeline operator analysis
    print("\n📊 Analyzing pipeline operators...")
    pipeline_stats = df_analysis.groupby('pipeline_name').agg({
        'scheduled_quantity': ['count', 'sum', 'mean'],
        'loc_name': 'nunique',
        'connecting_pipeline': lambda x: x.notna().sum(),
        'connecting_entity': lambda x: x.notna().sum()
    }).round(2)
    
    pipeline_stats.columns = ['total_records', 'total_volume', 'avg_volume', 
                             'unique_locations', 'connections_count', 'entities_count']
    pipeline_stats = pipeline_stats.reset_index()
    pipeline_stats = pipeline_stats.sort_values('total_volume', ascending=False)
    
    print(f"   📈 Found {len(pipeline_stats)} unique pipeline operators")
    print(f"   📈 Top operator: {pipeline_stats.iloc[0]['pipeline_name']} ({pipeline_stats.iloc[0]['total_volume']:,.0f} total volume)")
    
    # Location analysis
    print("\n📊 Analyzing delivery locations...")
    location_stats = df_analysis.groupby('loc_name').agg({
        'scheduled_quantity': ['count', 'sum', 'mean'],
        'pipeline_name': 'nunique',
        'connecting_pipeline': lambda x: x.notna().sum(),
        'connecting_entity': lambda x: x.notna().sum(),
        'category_short': lambda x: x.mode().iloc[0] if len(x.mode()) > 0 else 'Unknown'
    }).round(2)
    
    location_stats.columns = ['total_records', 'total_volume', 'avg_volume',
                             'pipeline_operators', 'connections_count', 'entities_count', 'primary_category']
    location_stats = location_stats.reset_index()
    location_stats = location_stats.sort_values('total_volume', ascending=False)
    
    print(f"   📈 Found {len(location_stats)} unique delivery locations")
    print(f"   📈 Busiest location: {location_stats.iloc[0]['loc_name']} ({location_stats.iloc[0]['total_volume']:,.0f} total volume)")
    
    # Connection analysis
    print("\n📊 Analyzing network connections...")
    connection_stats = df_analysis[df_analysis['connecting_pipeline'].notna()].groupby('connecting_pipeline').agg({
        'scheduled_quantity': ['count', 'sum'],
        'pipeline_name': 'nunique',
        'loc_name': 'nunique'
    }).round(2)
    
    connection_stats.columns = ['connection_records', 'connection_volume', 'source_pipelines', 'connection_points']
    connection_stats = connection_stats.reset_index()
    connection_stats = connection_stats.sort_values('connection_volume', ascending=False)
    
    print(f"   📈 Found {len(connection_stats)} connecting pipelines")
    print(f"   📈 Most connected: {connection_stats.iloc[0]['connecting_pipeline'] if len(connection_stats) > 0 else 'None'}")
    
    # Entity analysis
    entity_stats = df_analysis[df_analysis['connecting_entity'].notna()].groupby('connecting_entity').agg({
        'scheduled_quantity': ['count', 'sum'],
        'pipeline_name': 'nunique',
        'loc_name': 'nunique'
    }).round(2)
    
    entity_stats.columns = ['entity_records', 'entity_volume', 'source_pipelines', 'entity_locations']
    entity_stats = entity_stats.reset_index()
    entity_stats = entity_stats.sort_values('entity_volume', ascending=False)
    
    print(f"   📈 Found {len(entity_stats)} connecting entities")
    
    # Infrastructure metadata
    infrastructure_metadata = {
        "analysis_timestamp": datetime.now().isoformat(),
        "phase": "2.1 - Infrastructure Mapping",
        "pipeline_operators": {
            "total_operators": int(len(pipeline_stats)),
            "top_operator": pipeline_stats.iloc[0]['pipeline_name'],
            "top_operator_volume": float(pipeline_stats.iloc[0]['total_volume']),
            "avg_locations_per_operator": float(pipeline_stats['unique_locations'].mean()),
            "total_volume_all_operators": float(pipeline_stats['total_volume'].sum())
        },
        "delivery_locations": {
            "total_locations": int(len(location_stats)),
            "busiest_location": location_stats.iloc[0]['loc_name'],
            "busiest_location_volume": float(location_stats.iloc[0]['total_volume']),
            "avg_operators_per_location": float(location_stats['pipeline_operators'].mean()),
            "multi_operator_locations": int((location_stats['pipeline_operators'] > 1).sum())
        },
        "network_connections": {
            "connecting_pipelines": int(len(connection_stats)),
            "connecting_entities": int(len(entity_stats)),
            "connection_coverage": float((df_analysis['connecting_pipeline'].notna().sum() / len(df_analysis)) * 100),
            "entity_coverage": float((df_analysis['connecting_entity'].notna().sum() / len(df_analysis)) * 100)
        }
    }
    
    # Save data files
    print(f"\n💾 Saving results to: {OUTPUT_DIR}")
    
    # Save analysis tables
    pipeline_stats.to_csv(OUTPUT_DIR / "pipeline_operators.csv", index=False)
    pipeline_stats.to_excel(OUTPUT_DIR / "pipeline_operators.xlsx", index=False)
    
    location_stats.to_csv(OUTPUT_DIR / "delivery_locations.csv", index=False)
    location_stats.to_excel(OUTPUT_DIR / "delivery_locations.xlsx", index=False)
    
    if len(connection_stats) > 0:
        connection_stats.to_csv(OUTPUT_DIR / "network_connections.csv", index=False)
        connection_stats.to_excel(OUTPUT_DIR / "network_connections.xlsx", index=False)
    
    entity_stats.to_csv(OUTPUT_DIR / "connecting_entities.csv", index=False)
    entity_stats.to_excel(OUTPUT_DIR / "connecting_entities.xlsx", index=False)
    
    # Save metadata
    with open(OUTPUT_DIR / "infrastructure_metadata.json", 'w') as f:
        json.dump(infrastructure_metadata, f, indent=2)
    
    # Create visualizations
    print("📊 Creating infrastructure visualizations...")
    
    # 1. Top 20 Pipeline Operators by Volume
    plt.figure(figsize=(14, 8))
    top_pipelines = pipeline_stats.head(20)
    bars = plt.barh(range(len(top_pipelines)), top_pipelines['total_volume'] / 1e9, 
                    color='steelblue', alpha=0.7)
    plt.title('Top 20 Pipeline Operators by Total Volume\nNatural Gas Pipeline Infrastructure', 
              fontsize=14, fontweight='bold')
    plt.xlabel('Total Volume (Billions)', fontsize=12)
    plt.ylabel('Pipeline Operators', fontsize=12)
    plt.yticks(range(len(top_pipelines)), top_pipelines['pipeline_name'], rotation=0)
    
    # Add value labels
    for i, bar in enumerate(bars):
        width = bar.get_width()
        plt.text(width + 0.1, bar.get_y() + bar.get_height()/2,
                f'{width:.1f}B', ha='left', va='center', fontsize=9)
    
    plt.grid(axis='x', alpha=0.3)
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "top_pipeline_operators.png", dpi=150, bbox_inches='tight')
    plt.close()
    
    # 2. Top 20 Busiest Delivery Locations
    plt.figure(figsize=(14, 8))
    top_locations = location_stats.head(20)
    bars = plt.barh(range(len(top_locations)), top_locations['total_volume'] / 1e6, 
                    color='darkgreen', alpha=0.7)
    plt.title('Top 20 Busiest Delivery Locations by Volume\nNatural Gas Pipeline Infrastructure', 
              fontsize=14, fontweight='bold')
    plt.xlabel('Total Volume (Millions)', fontsize=12)
    plt.ylabel('Delivery Locations', fontsize=12)
    
    # Truncate long location names for readability
    location_labels = [name[:40] + '...' if len(name) > 40 else name for name in top_locations['loc_name']]
    plt.yticks(range(len(top_locations)), location_labels, rotation=0)
    
    # Add value labels
    for i, bar in enumerate(bars):
        width = bar.get_width()
        plt.text(width + width*0.01, bar.get_y() + bar.get_height()/2,
                f'{width:.1f}M', ha='left', va='center', fontsize=9)
    
    plt.grid(axis='x', alpha=0.3)
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "top_delivery_locations.png", dpi=150, bbox_inches='tight')
    plt.close()
    
    # 3. Pipeline Operator Size Distribution
    plt.figure(figsize=(12, 6))
    volume_bins = [0, 1e6, 10e6, 100e6, 1e9, 10e9, float('inf')]
    volume_labels = ['<1M', '1M-10M', '10M-100M', '100M-1B', '1B-10B', '>10B']
    pipeline_stats['volume_category'] = pd.cut(pipeline_stats['total_volume'], 
                                              bins=volume_bins, labels=volume_labels)
    
    size_dist = pipeline_stats['volume_category'].value_counts().reindex(volume_labels)
    bars = plt.bar(range(len(size_dist)), size_dist.values, color='coral', alpha=0.7)
    plt.title('Pipeline Operator Size Distribution\nNatural Gas Pipeline Infrastructure', 
              fontsize=14, fontweight='bold')
    plt.xlabel('Volume Category', fontsize=12)
    plt.ylabel('Number of Operators', fontsize=12)
    plt.xticks(range(len(size_dist)), size_dist.index, rotation=45)
    
    # Add count labels
    for i, bar in enumerate(bars):
        height = bar.get_height()
        plt.text(bar.get_x() + bar.get_width()/2., height + 0.5,
                f'{int(height)}', ha='center', va='bottom', fontsize=10)
    
    plt.grid(axis='y', alpha=0.3)
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "operator_size_distribution.png", dpi=150, bbox_inches='tight')
    plt.close()
    
    # 4. Location Multi-Operator Analysis
    plt.figure(figsize=(12, 6))
    operator_counts = location_stats['pipeline_operators'].value_counts().sort_index()
    bars = plt.bar(range(len(operator_counts)), operator_counts.values, color='purple', alpha=0.7)
    plt.title('Delivery Locations by Number of Operators\nNatural Gas Pipeline Infrastructure', 
              fontsize=14, fontweight='bold')
    plt.xlabel('Number of Pipeline Operators per Location', fontsize=12)
    plt.ylabel('Number of Locations', fontsize=12)
    plt.xticks(range(len(operator_counts)), operator_counts.index, rotation=0)
    
    # Add count labels
    for i, bar in enumerate(bars):
        height = bar.get_height()
        plt.text(bar.get_x() + bar.get_width()/2., height + height*0.01,
                f'{int(height):,}', ha='center', va='bottom', fontsize=10)
    
    plt.grid(axis='y', alpha=0.3)
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "location_operator_distribution.png", dpi=150, bbox_inches='tight')
    plt.close()
    
    # 5. Network Connectivity Analysis
    if len(connection_stats) > 0:
        plt.figure(figsize=(14, 8))
        top_connections = connection_stats.head(15)
        bars = plt.barh(range(len(top_connections)), top_connections['connection_volume'] / 1e6, 
                        color='orange', alpha=0.7)
        plt.title('Top 15 Connecting Pipelines by Volume\nNatural Gas Pipeline Network', 
                  fontsize=14, fontweight='bold')
        plt.xlabel('Connection Volume (Millions)', fontsize=12)
        plt.ylabel('Connecting Pipelines', fontsize=12)
        
        # Truncate long names
        connection_labels = [name[:40] + '...' if len(name) > 40 else name 
                           for name in top_connections['connecting_pipeline']]
        plt.yticks(range(len(top_connections)), connection_labels, rotation=0)
        
        # Add value labels
        for i, bar in enumerate(bars):
            width = bar.get_width()
            plt.text(width + width*0.01, bar.get_y() + bar.get_height()/2,
                    f'{width:.1f}M', ha='left', va='center', fontsize=9)
        
        plt.grid(axis='x', alpha=0.3)
        plt.tight_layout()
        plt.savefig(OUTPUT_DIR / "top_connecting_pipelines.png", dpi=150, bbox_inches='tight')
        plt.close()
    
    # 6. Infrastructure Concentration Analysis
    plt.figure(figsize=(12, 8))
    
    # Top 10 operators market share
    plt.subplot(2, 1, 1)
    top_10_volume = pipeline_stats.head(10)['total_volume'].sum()
    total_volume = pipeline_stats['total_volume'].sum()
    market_share_top10 = (top_10_volume / total_volume) * 100
    
    cumulative_share = (pipeline_stats['total_volume'].cumsum() / total_volume * 100).head(20)
    plt.plot(range(1, len(cumulative_share)+1), cumulative_share.values, 
             marker='o', linewidth=2, markersize=4, color='red')
    plt.title('Market Concentration: Cumulative Volume Share\nTop 20 Pipeline Operators', 
              fontsize=12, fontweight='bold')
    plt.xlabel('Operator Rank', fontsize=10)
    plt.ylabel('Cumulative Volume Share (%)', fontsize=10)
    plt.grid(True, alpha=0.3)
    
    # Add key percentages
    plt.axhline(y=50, color='gray', linestyle='--', alpha=0.7)
    plt.axhline(y=80, color='gray', linestyle='--', alpha=0.7)
    plt.text(15, 52, '50%', fontsize=9, color='gray')
    plt.text(15, 82, '80%', fontsize=9, color='gray')
    
    # Connection coverage
    plt.subplot(2, 1, 2)
    coverage_data = [
        infrastructure_metadata['network_connections']['connection_coverage'],
        infrastructure_metadata['network_connections']['entity_coverage']
    ]
    coverage_labels = ['Pipeline Connections', 'Entity Connections']
    bars = plt.bar(coverage_labels, coverage_data, color=['lightblue', 'lightcoral'], alpha=0.7)
    plt.title('Network Connection Coverage\nPercentage of Records with Connection Data', 
              fontsize=12, fontweight='bold')
    plt.ylabel('Coverage (%)', fontsize=10)
    
    # Add percentage labels
    for i, bar in enumerate(bars):
        height = bar.get_height()
        plt.text(bar.get_x() + bar.get_width()/2., height + 1,
                f'{height:.1f}%', ha='center', va='bottom', fontsize=11, fontweight='bold')
    
    plt.ylim(0, 100)
    plt.grid(axis='y', alpha=0.3)
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "infrastructure_concentration.png", dpi=150, bbox_inches='tight')
    plt.close()
    
    # Generate comprehensive text summary
    summary_text = f"""
# Phase 2.1: Infrastructure Mapping Analysis Results
Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}

## Executive Summary
The natural gas pipeline infrastructure analysis reveals a complex network of {infrastructure_metadata['pipeline_operators']['total_operators']} pipeline operators managing {infrastructure_metadata['delivery_locations']['total_locations']:,} delivery locations across the United States, with significant concentration among major operators and extensive interconnection patterns.

## Pipeline Operator Analysis

### Scale and Distribution
- **Total Operators**: {infrastructure_metadata['pipeline_operators']['total_operators']} companies
- **Leading Operator**: {infrastructure_metadata['pipeline_operators']['top_operator']}
- **Top Operator Volume**: {infrastructure_metadata['pipeline_operators']['top_operator_volume']:,.0f} units
- **Average Locations per Operator**: {infrastructure_metadata['pipeline_operators']['avg_locations_per_operator']:.1f}
- **Total System Volume**: {infrastructure_metadata['pipeline_operators']['total_volume_all_operators']:,.0f} units

### Top 10 Pipeline Operators by Volume
"""
    
    for i, row in pipeline_stats.head(10).iterrows():
        rank = i + 1
        share = (row['total_volume'] / infrastructure_metadata['pipeline_operators']['total_volume_all_operators']) * 100
        summary_text += f"{rank}. **{row['pipeline_name']}**: {row['total_volume']:,.0f} units ({share:.1f}% market share)\n"
    
    summary_text += f"""

## Delivery Location Analysis

### Network Scope
- **Total Delivery Locations**: {infrastructure_metadata['delivery_locations']['total_locations']:,}
- **Busiest Location**: {infrastructure_metadata['delivery_locations']['busiest_location']}
- **Peak Location Volume**: {infrastructure_metadata['delivery_locations']['busiest_location_volume']:,.0f} units
- **Multi-Operator Locations**: {infrastructure_metadata['delivery_locations']['multi_operator_locations']:,} locations
- **Average Operators per Location**: {infrastructure_metadata['delivery_locations']['avg_operators_per_location']:.1f}

### Top 10 Busiest Delivery Locations
"""
    
    for i, row in location_stats.head(10).iterrows():
        rank = i + 1
        summary_text += f"{rank}. **{row['loc_name'][:50]}**: {row['total_volume']:,.0f} units ({row['primary_category']})\n"
    
    summary_text += f"""

## Network Connection Analysis

### Connectivity Overview
- **Connecting Pipelines**: {infrastructure_metadata['network_connections']['connecting_pipelines']} systems
- **Connecting Entities**: {infrastructure_metadata['network_connections']['connecting_entities']} entities
- **Pipeline Connection Coverage**: {infrastructure_metadata['network_connections']['connection_coverage']:.1f}% of records
- **Entity Connection Coverage**: {infrastructure_metadata['network_connections']['entity_coverage']:.1f}% of records

### Network Characteristics
"""
    
    if len(connection_stats) > 0:
        summary_text += f"- **Most Connected Pipeline**: {connection_stats.iloc[0]['connecting_pipeline']}\n"
        summary_text += f"- **Top Connection Volume**: {connection_stats.iloc[0]['connection_volume']:,.0f} units\n"
    
    if len(entity_stats) > 0:
        summary_text += f"- **Most Active Entity**: {entity_stats.iloc[0]['connecting_entity']}\n"
        summary_text += f"- **Top Entity Volume**: {entity_stats.iloc[0]['entity_volume']:,.0f} units\n"
    
    # Calculate market concentration
    top_5_share = (pipeline_stats.head(5)['total_volume'].sum() / infrastructure_metadata['pipeline_operators']['total_volume_all_operators']) * 100
    top_10_share = (pipeline_stats.head(10)['total_volume'].sum() / infrastructure_metadata['pipeline_operators']['total_volume_all_operators']) * 100
    
    summary_text += f"""

## Market Structure Analysis

### Industry Concentration
- **Top 5 Operators**: {top_5_share:.1f}% of total volume
- **Top 10 Operators**: {top_10_share:.1f}% of total volume
- **Market Structure**: {'Highly concentrated' if top_5_share > 60 else 'Moderately concentrated' if top_5_share > 40 else 'Fragmented'} industry
- **Competition Level**: {'Limited' if top_10_share > 80 else 'Moderate' if top_10_share > 60 else 'High'} competitive environment

### Infrastructure Patterns
- **Hub Locations**: {(location_stats['pipeline_operators'] > 3).sum()} locations serve 4+ operators
- **Network Density**: {infrastructure_metadata['network_connections']['connection_coverage']:.1f}% interconnection rate
- **Operational Scale**: {(pipeline_stats['unique_locations'] > 100).sum()} operators manage 100+ locations

## Key Infrastructure Insights

### Network Architecture
1. **Hub-and-Spoke Model**: Major operators dominate with extensive location networks
2. **Interconnected System**: {infrastructure_metadata['network_connections']['connection_coverage']:.1f}% of operations involve pipeline connections
3. **Geographic Reach**: {infrastructure_metadata['delivery_locations']['total_locations']:,} delivery points indicate comprehensive coverage
4. **Operational Complexity**: Multi-operator locations suggest shared infrastructure and coordination

### Business Implications
1. **Market Power**: Top operators control significant volume shares and infrastructure
2. **Network Effects**: Interconnected system creates dependencies and coordination needs
3. **Capacity Planning**: Hub locations require careful capacity management
4. **Regulatory Oversight**: Concentrated market structure may require antitrust monitoring

### Operational Characteristics
1. **Scale Economies**: Large operators manage extensive location networks efficiently
2. **Infrastructure Sharing**: Multi-operator locations indicate collaborative arrangements
3. **Network Resilience**: Interconnected system provides redundancy and flexibility
4. **Market Access**: Extensive delivery network ensures broad market coverage

## Recommendations for Subsequent Analysis

### Phase 2.2 Geographic Distribution Priorities
1. **Regional Concentration**: Map operator presence by state/region
2. **Geographic Market Power**: Analyze operator dominance in specific areas
3. **Infrastructure Gaps**: Identify underserved regions or capacity constraints

### Phase 2.3 Transaction Flow Priorities
1. **Flow Direction Analysis**: Examine receipt vs delivery patterns by operator
2. **Capacity Utilization**: Analyze volume patterns relative to infrastructure capacity
3. **Network Bottlenecks**: Identify high-volume connection points and constraints

### Analysis Considerations
1. **Regulatory Context**: Consider FERC oversight and market power regulations
2. **Infrastructure Investment**: Analyze capacity expansion patterns and needs
3. **Competitive Dynamics**: Examine market entry barriers and competitive positioning
4. **Operational Efficiency**: Compare operator performance metrics and utilization rates

---
*This analysis represents Phase 2.1 of the 6-phase EDA framework for natural gas pipeline data analytics.*
"""
    
    with open(OUTPUT_DIR / "infrastructure_analysis_summary.md", 'w') as f:
        f.write(summary_text)
    
    # Print summary to console
    print("\n" + "="*60)
    print("🏭 PHASE 2.1 ANALYSIS COMPLETE")
    print("="*60)
    print(f"✅ Pipeline Operators: {infrastructure_metadata['pipeline_operators']['total_operators']} companies")
    print(f"✅ Delivery Locations: {infrastructure_metadata['delivery_locations']['total_locations']:,} points")
    print(f"✅ Market Concentration: Top 10 operators control {top_10_share:.1f}% of volume")
    print(f"✅ Network Connectivity: {infrastructure_metadata['network_connections']['connection_coverage']:.1f}% connection coverage")
    print(f"✅ Leading Operator: {infrastructure_metadata['pipeline_operators']['top_operator']}")
    print(f"\n📁 All results saved to: {OUTPUT_DIR}")
    print(f"📄 Files created:")
    print(f"   - pipeline_operators.csv/xlsx (operator analysis)")
    print(f"   - delivery_locations.csv/xlsx (location analysis)")
    if len(connection_stats) > 0:
        print(f"   - network_connections.csv/xlsx (connection analysis)")
    print(f"   - connecting_entities.csv/xlsx (entity analysis)")
    print(f"   - infrastructure_metadata.json (analysis metadata)")
    print(f"   - infrastructure_analysis_summary.md (comprehensive text summary)")
    print(f"   - top_pipeline_operators.png")
    print(f"   - top_delivery_locations.png")
    print(f"   - operator_size_distribution.png")
    print(f"   - location_operator_distribution.png")
    if len(connection_stats) > 0:
        print(f"   - top_connecting_pipelines.png")
    print(f"   - infrastructure_concentration.png")
    
    return pipeline_stats, location_stats, connection_stats, entity_stats, infrastructure_metadata

if __name__ == "__main__":
    pipeline_stats, location_stats, connection_stats, entity_stats, infrastructure_metadata = analyze_infrastructure_mapping()
