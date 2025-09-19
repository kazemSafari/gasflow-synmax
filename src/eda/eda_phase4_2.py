#!/usr/bin/env python3
"""
Phase 4.2: Network Analysis Tool
Analytics Orchestration System - Natural Gas Pipeline Data

Provides comprehensive network analysis including:
- Pipeline interconnection mapping
- Hub identification (high-connectivity points)
- Bottleneck detection through volume concentration
- Network topology analysis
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
from collections import Counter
import networkx as nx
warnings.filterwarnings('ignore')

# Configuration (canonical-first)
DATA_FILE = get_canonical_data_file()
OUTPUT_DIR = results_dir() / "eda/phase4-2_network_analysis"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# Plotting configuration
plt.style.use('default')
sns.set_palette("husl")
plt.rcParams['figure.figsize'] = (12, 8)
plt.rcParams['font.size'] = 10
plt.rcParams['axes.grid'] = True
plt.rcParams['savefig.dpi'] = 150
plt.rcParams['figure.max_open_warning'] = 0
plt.ioff()

def analyze_network_topology():
    """Phase 4.2: Complete network topology analysis."""
    
    print("🌐 Phase 4.2: Network Analysis Tool")
    print("=" * 60)
    
    # Load data
    print(f"📁 Loading data from: {DATA_FILE}")
    df = pd.read_parquet(DATA_FILE)
    
    # Exclude non-analytical columns
    excluded_cols = ['latitude', 'longitude', 'country_name']
    analytical_cols = [col for col in df.columns if col not in excluded_cols]
    df = df[analytical_cols].copy()
    
    # Clean data
    df = df.dropna(subset=['scheduled_quantity'])
    df['abs_volume'] = df['scheduled_quantity'].abs()
    
    print(f"📊 Dataset: {len(df):,} records × {len(df.columns)} analytical columns")
    
    # Initialize results
    results = {}
    metadata = {
        'phase': '4.2',
        'title': 'Network Analysis',
        'generated_at': datetime.now().isoformat(),
        'total_records': len(df),
        'analysis_focus': 'pipeline network topology and connectivity'
    }
    
    # 1. Hub Identification Analysis
    print("\n1️⃣ Hub Identification Analysis")
    
    # Analyze delivery locations as potential hubs
    location_analysis = df.groupby('loc_name').agg({
        'pipeline_name': 'nunique',
        'connecting_pipeline': 'nunique',
        'connecting_entity': 'nunique',
        'state_abb': 'nunique',
        'abs_volume': ['sum', 'mean'],
        'scheduled_quantity': 'count'
    }).round(2)
    
    location_analysis.columns = [
        'unique_pipelines', 'unique_connecting_pipelines', 'unique_connecting_entities',
        'unique_states', 'total_volume', 'mean_volume', 'transaction_count'
    ]
    
    # Calculate hub metrics
    location_analysis['connectivity_score'] = (
        location_analysis['unique_pipelines'] * 2 +
        location_analysis['unique_connecting_pipelines'] +
        location_analysis['unique_connecting_entities']
    )
    location_analysis['volume_per_connection'] = location_analysis['total_volume'] / location_analysis['connectivity_score']
    
    # Identify top hubs
    top_hubs = location_analysis.sort_values('connectivity_score', ascending=False).head(20)
    top_hubs.to_csv(OUTPUT_DIR / "network_hubs_analysis.csv")
    top_hubs.to_excel(OUTPUT_DIR / "network_hubs_analysis.xlsx")
    
    print(f"   Analyzed {len(location_analysis)} delivery locations")
    print(f"   Top hub: {top_hubs.index[0]} (connectivity: {top_hubs.iloc[0]['connectivity_score']:.0f})")
    print(f"   Average connectivity: {location_analysis['connectivity_score'].mean():.1f}")
    
    # 2. Pipeline Interconnection Analysis
    print("\n2️⃣ Pipeline Interconnection Analysis")
    
    # Analyze connecting pipelines
    connection_data = df[df['connecting_pipeline'].notna()].copy()
    
    if len(connection_data) > 0:
        interconnection_analysis = connection_data.groupby(['pipeline_name', 'connecting_pipeline']).agg({
            'abs_volume': ['sum', 'count'],
            'loc_name': 'nunique',
            'state_abb': 'nunique'
        }).round(2)
        
        interconnection_analysis.columns = [
            'total_volume', 'transaction_count', 'unique_locations', 'unique_states'
        ]
        
        interconnection_analysis = interconnection_analysis.reset_index()
        interconnection_analysis = interconnection_analysis.sort_values('total_volume', ascending=False)
        
        # Save top interconnections
        top_interconnections = interconnection_analysis.head(50)
        top_interconnections.to_csv(OUTPUT_DIR / "pipeline_interconnections.csv", index=False)
        top_interconnections.to_excel(OUTPUT_DIR / "pipeline_interconnections.xlsx", index=False)
        
        print(f"   Analyzed {len(interconnection_analysis)} pipeline interconnections")
        print(f"   Top interconnection: {top_interconnections.iloc[0]['pipeline_name']} ↔ {top_interconnections.iloc[0]['connecting_pipeline']}")
    else:
        print("   No interconnection data available")
    
    # 3. Network Centrality Analysis
    print("\n3️⃣ Network Centrality Analysis")
    
    # Pipeline network centrality
    pipeline_centrality = df.groupby('pipeline_name').agg({
        'loc_name': 'nunique',
        'state_abb': 'nunique',
        'connecting_pipeline': 'nunique',
        'connecting_entity': 'nunique',
        'abs_volume': 'sum',
        'scheduled_quantity': 'count'
    }).round(2)
    
    pipeline_centrality.columns = [
        'unique_locations', 'unique_states', 'unique_connecting_pipelines',
        'unique_connecting_entities', 'total_volume', 'transaction_count'
    ]
    
    # Calculate centrality metrics
    pipeline_centrality['geographic_centrality'] = pipeline_centrality['unique_states'] / pipeline_centrality['unique_locations']
    pipeline_centrality['connection_centrality'] = (
        pipeline_centrality['unique_connecting_pipelines'] + 
        pipeline_centrality['unique_connecting_entities']
    ) / pipeline_centrality['unique_locations']
    pipeline_centrality['volume_centrality'] = pipeline_centrality['total_volume'] / pipeline_centrality['unique_locations']
    
    # Sort by overall centrality
    pipeline_centrality['overall_centrality'] = (
        pipeline_centrality['unique_locations'] * 0.3 +
        pipeline_centrality['unique_states'] * 0.2 +
        pipeline_centrality['unique_connecting_pipelines'] * 0.25 +
        pipeline_centrality['unique_connecting_entities'] * 0.25
    )
    
    pipeline_centrality = pipeline_centrality.sort_values('overall_centrality', ascending=False)
    
    # Save top central pipelines
    top_central_pipelines = pipeline_centrality.head(25)
    top_central_pipelines.to_csv(OUTPUT_DIR / "pipeline_centrality_analysis.csv")
    top_central_pipelines.to_excel(OUTPUT_DIR / "pipeline_centrality_analysis.xlsx")
    
    print(f"   Analyzed {len(pipeline_centrality)} pipelines for centrality")
    print(f"   Most central pipeline: {top_central_pipelines.index[0]}")
    
    # 4. Bottleneck Detection
    print("\n4️⃣ Bottleneck Detection Analysis")
    
    # Identify potential bottlenecks based on volume concentration
    state_pipeline_volume = df.groupby(['state_abb', 'pipeline_name'])['abs_volume'].sum().reset_index()
    
    # Calculate state-level pipeline concentration
    state_concentration = []
    for state in state_pipeline_volume['state_abb'].unique():
        state_data = state_pipeline_volume[state_pipeline_volume['state_abb'] == state]
        total_volume = state_data['abs_volume'].sum()
        top_pipeline_volume = state_data['abs_volume'].max()
        concentration_ratio = top_pipeline_volume / total_volume if total_volume > 0 else 0
        
        state_concentration.append({
            'state': state,
            'total_volume': total_volume,
            'top_pipeline_volume': top_pipeline_volume,
            'concentration_ratio': concentration_ratio,
            'num_pipelines': len(state_data),
            'hhi_index': sum((vol / total_volume) ** 2 for vol in state_data['abs_volume']) if total_volume > 0 else 0
        })
    
    bottleneck_analysis = pd.DataFrame(state_concentration)
    bottleneck_analysis = bottleneck_analysis.sort_values('concentration_ratio', ascending=False)
    
    # Identify potential bottlenecks (high concentration)
    potential_bottlenecks = bottleneck_analysis[bottleneck_analysis['concentration_ratio'] > 0.7]
    
    bottleneck_analysis.to_csv(OUTPUT_DIR / "bottleneck_analysis.csv", index=False)
    bottleneck_analysis.to_excel(OUTPUT_DIR / "bottleneck_analysis.xlsx", index=False)
    
    print(f"   Analyzed {len(bottleneck_analysis)} states for bottlenecks")
    print(f"   Potential bottlenecks identified: {len(potential_bottlenecks)}")
    if len(potential_bottlenecks) > 0:
        print(f"   Highest concentration: {potential_bottlenecks.iloc[0]['state']} ({potential_bottlenecks.iloc[0]['concentration_ratio']:.1%})")
    
    # 5. Network Visualization Preparation
    print("\n5️⃣ Network Visualization Analysis")
    
    # Create network edge data for visualization
    if len(connection_data) > 0:
        # Pipeline-to-pipeline connections
        network_edges = connection_data.groupby(['pipeline_name', 'connecting_pipeline']).agg({
            'abs_volume': 'sum',
            'scheduled_quantity': 'count'
        }).reset_index()
        
        network_edges.columns = ['source', 'target', 'weight', 'transaction_count']
        network_edges = network_edges.sort_values('weight', ascending=False)
        
        # Save network data
        network_edges.head(100).to_csv(OUTPUT_DIR / "network_edges.csv", index=False)
        network_edges.head(100).to_excel(OUTPUT_DIR / "network_edges.xlsx", index=False)
        
        # Create simple network visualization
        try:
            # Use top 20 connections for visualization
            top_edges = network_edges.head(20)
            
            plt.figure(figsize=(15, 10))
            
            # Create a simple network plot using matplotlib
            nodes = list(set(top_edges['source'].tolist() + top_edges['target'].tolist()))
            node_positions = {node: (i % 5, i // 5) for i, node in enumerate(nodes)}
            
            # Plot edges
            for _, edge in top_edges.iterrows():
                source_pos = node_positions[edge['source']]
                target_pos = node_positions[edge['target']]
                
                plt.plot([source_pos[0], target_pos[0]], [source_pos[1], target_pos[1]], 
                        'b-', alpha=0.6, linewidth=edge['weight']/max(top_edges['weight'])*5)
            
            # Plot nodes
            for node, pos in node_positions.items():
                plt.scatter(pos[0], pos[1], s=200, c='red', alpha=0.7)
                plt.text(pos[0], pos[1], node[:10], fontsize=8, ha='center', va='center')
            
            plt.title('Pipeline Network Connections (Top 20 by Volume)')
            plt.axis('off')
            plt.tight_layout()
            plt.savefig(OUTPUT_DIR / "network_visualization.png", dpi=150, bbox_inches='tight')
            plt.close()
            
        except Exception as e:
            print(f"   Network visualization skipped: {e}")
    
    # 6. Create comprehensive plots
    print("\n6️⃣ Creating Visualization Plots")
    
    # Hub connectivity plot
    fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(15, 12))
    
    # Top hubs by connectivity
    top_10_hubs = top_hubs.head(10)
    ax1.barh(range(len(top_10_hubs)), top_10_hubs['connectivity_score'], alpha=0.7)
    ax1.set_yticks(range(len(top_10_hubs)))
    ax1.set_yticklabels([name[:20] + '...' if len(name) > 20 else name for name in top_10_hubs.index])
    ax1.set_xlabel('Connectivity Score')
    ax1.set_title('Top 10 Network Hubs by Connectivity')
    
    # Pipeline centrality
    top_10_central = top_central_pipelines.head(10)
    ax2.barh(range(len(top_10_central)), top_10_central['overall_centrality'], alpha=0.7, color='orange')
    ax2.set_yticks(range(len(top_10_central)))
    ax2.set_yticklabels([name[:20] + '...' if len(name) > 20 else name for name in top_10_central.index])
    ax2.set_xlabel('Overall Centrality')
    ax2.set_title('Top 10 Pipelines by Network Centrality')
    
    # State concentration (bottlenecks)
    top_10_concentrated = bottleneck_analysis.head(10)
    ax3.bar(top_10_concentrated['state'], top_10_concentrated['concentration_ratio'], alpha=0.7, color='red')
    ax3.set_xlabel('State')
    ax3.set_ylabel('Concentration Ratio')
    ax3.set_title('Top 10 States by Pipeline Concentration')
    ax3.tick_params(axis='x', rotation=45)
    
    # HHI Index distribution
    ax4.hist(bottleneck_analysis['hhi_index'], bins=20, alpha=0.7, color='green', edgecolor='black')
    ax4.set_xlabel('HHI Index')
    ax4.set_ylabel('Number of States')
    ax4.set_title('Market Concentration Distribution (HHI Index)')
    
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "network_analysis_summary.png", dpi=150, bbox_inches='tight')
    plt.close()
    
    # 7. Save comprehensive results
    print("\n7️⃣ Saving Results")
    
    # Save metadata
    with open(OUTPUT_DIR / "network_analysis_metadata.json", 'w') as f:
        json.dump(metadata, f, indent=2, default=str)
    
    # Compile results
    results = {
        'hub_analysis': {
            'total_locations': len(location_analysis),
            'top_hub': top_hubs.index[0],
            'average_connectivity': location_analysis['connectivity_score'].mean()
        },
        'centrality_analysis': {
            'total_pipelines': len(pipeline_centrality),
            'most_central': top_central_pipelines.index[0]
        },
        'bottleneck_analysis': {
            'total_states': len(bottleneck_analysis),
            'potential_bottlenecks': len(potential_bottlenecks),
            'highest_concentration_state': bottleneck_analysis.iloc[0]['state'],
            'highest_concentration_ratio': bottleneck_analysis.iloc[0]['concentration_ratio']
        }
    }
    
    # Save complete results
    with open(OUTPUT_DIR / "network_analysis_results.json", 'w') as f:
        json.dump(results, f, indent=2, default=str)
    
    # Create summary report
    summary_report = f"""# Phase 4.2: Network Analysis Summary

## Overview
- **Total Records**: {len(df):,}
- **Analysis Date**: {datetime.now().strftime('%Y-%m-%d %H:%M')}
- **Network Elements**: Locations, pipelines, interconnections

## Key Findings

### Network Hubs
- **Total Locations**: {len(location_analysis):,}
- **Top Hub**: {top_hubs.index[0]}
- **Average Connectivity**: {location_analysis['connectivity_score'].mean():.1f}
- **Hub Concentration**: Top 10 hubs handle {(top_hubs.head(10)['total_volume'].sum() / location_analysis['total_volume'].sum() * 100):.1f}% of volume

### Pipeline Centrality
- **Total Pipelines**: {len(pipeline_centrality)}
- **Most Central**: {top_central_pipelines.index[0]}
- **Network Reach**: Top pipeline operates in {top_central_pipelines.iloc[0]['unique_states']:.0f} states

### Bottleneck Analysis
- **States Analyzed**: {len(bottleneck_analysis)}
- **Potential Bottlenecks**: {len(potential_bottlenecks)} states with >70% concentration
- **Highest Concentration**: {bottleneck_analysis.iloc[0]['state']} ({bottleneck_analysis.iloc[0]['concentration_ratio']:.1%})
- **Average HHI**: {bottleneck_analysis['hhi_index'].mean():.3f}

## Business Implications

### Network Resilience
- **Hub Dependency**: {'High' if top_hubs.iloc[0]['connectivity_score'] > 20 else 'Moderate'} connectivity concentration in top hubs
- **Geographic Distribution**: {'Distributed' if top_central_pipelines.iloc[0]['unique_states'] > 10 else 'Concentrated'} pipeline network

### Operational Risk
- **Bottleneck Risk**: {len(potential_bottlenecks)} states show high pipeline concentration
- **Market Competition**: {'Competitive' if bottleneck_analysis['hhi_index'].mean() < 0.25 else 'Concentrated'} market structure

### Strategic Opportunities
- **Infrastructure Investment**: High-connectivity hubs offer expansion opportunities
- **Market Entry**: Low-concentration states provide competitive entry points
- **Network Optimization**: Hub analysis identifies capacity expansion priorities

## Files Generated
- `network_analysis_summary.png` - Hub, centrality, and bottleneck analysis
- `network_visualization.png` - Pipeline network connections
- `network_hubs_analysis.csv/xlsx` - Top network hubs
- `pipeline_centrality_analysis.csv/xlsx` - Pipeline centrality metrics
- `bottleneck_analysis.csv/xlsx` - State-level concentration analysis
- `pipeline_interconnections.csv/xlsx` - Pipeline interconnection data
- `network_edges.csv/xlsx` - Network edge data for visualization
- `network_analysis_metadata.json` - Analysis metadata
- `network_analysis_results.json` - Complete results data

## Next Steps
- Investigate anomalies in high-concentration areas (Phase 5.1)
- Analyze market structure implications (Phase 5.2)
- Develop network resilience metrics and monitoring
"""
    
    with open(OUTPUT_DIR / "network_analysis_summary.md", 'w') as f:
        f.write(summary_report)
    
    print(f"✅ Phase 4.2 Complete! Results saved to: {OUTPUT_DIR}")
    print(f"📊 Generated {len(list(OUTPUT_DIR.glob('*')))} output files")
    
    return results

if __name__ == "__main__":
    analyze_network_topology()
