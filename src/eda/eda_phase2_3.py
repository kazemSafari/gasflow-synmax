#!/usr/bin/env python3
"""
Phase 2.3: Transaction Flow Tool
Analytics Orchestration System - Natural Gas Pipeline Data

Provides comprehensive transaction flow analysis including:
- Receipt vs delivery balance analysis
- Category breakdown (LDC/Interconnect/Production)
- Flow direction pattern analysis
- Volume flow analysis by transaction type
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
OUTPUT_DIR = results_dir() / "eda/phase2-3_transaction_flow"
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

def analyze_transaction_flow():
    """Phase 2.3: Complete transaction flow analysis."""
    
    print("🔄 Phase 2.3: Transaction Flow Tool")
    print("=" * 60)
    
    # Load data
    print(f"📁 Loading data from: {DATA_FILE}")
    df = pd.read_parquet(DATA_FILE)
    
    # Exclude non-analytical columns
    excluded_cols = ['latitude', 'longitude', 'country_name']
    analytical_cols = [col for col in df.columns if col not in excluded_cols]
    df_analysis = df[analytical_cols].copy()
    
    print(f"✅ Data loaded: {len(df_analysis):,} records")
    print(f"🔄 Flow columns: rec_del_sign, category_short")
    
    # Basic flow analysis
    print("\n📊 Analyzing transaction flow patterns...")
    
    # Receipt vs Delivery analysis
    flow_counts = df_analysis['rec_del_sign'].value_counts().sort_index()
    receipts = flow_counts.get(1, 0)
    deliveries = flow_counts.get(-1, 0)
    total_transactions = receipts + deliveries
    
    print(f"   📈 Total transactions: {total_transactions:,}")
    print(f"   📈 Receipts: {receipts:,} ({receipts/total_transactions*100:.1f}%)")
    print(f"   📈 Deliveries: {deliveries:,} ({deliveries/total_transactions*100:.1f}%)")
    
    # Volume analysis by flow direction
    volume_by_flow = df_analysis.groupby('rec_del_sign')['scheduled_quantity'].agg(['count', 'sum', 'mean']).round(2)
    volume_by_flow.index = ['Delivery', 'Receipt']
    
    # Category analysis
    print("\n📊 Analyzing category patterns...")
    category_stats = df_analysis.groupby('category_short').agg({
        'scheduled_quantity': ['count', 'sum', 'mean'],
        'rec_del_sign': lambda x: (x == 1).sum(),  # Receipt count
        'pipeline_name': 'nunique',
        'state_abb': 'nunique'
    }).round(2)
    
    category_stats.columns = ['total_records', 'total_volume', 'avg_volume', 
                             'receipt_count', 'unique_pipelines', 'unique_states']
    category_stats = category_stats.reset_index()
    category_stats['delivery_count'] = category_stats['total_records'] - category_stats['receipt_count']
    category_stats['receipt_ratio'] = (category_stats['receipt_count'] / category_stats['total_records'] * 100).round(1)
    category_stats = category_stats.sort_values('total_volume', ascending=False)
    
    print(f"   📈 Found {len(category_stats)} transaction categories")
    print(f"   📈 Top category: {category_stats.iloc[0]['category_short']} ({category_stats.iloc[0]['total_volume']:,.0f} total volume)")
    
    # Flow direction by category
    flow_category_cross = pd.crosstab(df_analysis['category_short'], df_analysis['rec_del_sign'], 
                                     values=df_analysis['scheduled_quantity'], aggfunc='sum')
    flow_category_cross.columns = ['Delivery_Volume', 'Receipt_Volume']
    flow_category_cross = flow_category_cross.fillna(0)
    flow_category_cross['Total_Volume'] = flow_category_cross['Delivery_Volume'] + flow_category_cross['Receipt_Volume']
    flow_category_cross['Net_Flow'] = flow_category_cross['Receipt_Volume'] - flow_category_cross['Delivery_Volume']
    flow_category_cross = flow_category_cross.sort_values('Total_Volume', ascending=False)
    
    # Pipeline flow analysis
    print("\n📊 Analyzing pipeline flow patterns...")
    pipeline_flow = df_analysis.groupby('pipeline_name').agg({
        'scheduled_quantity': ['count', 'sum'],
        'rec_del_sign': lambda x: (x == 1).sum(),
        'category_short': lambda x: x.mode().iloc[0] if len(x.mode()) > 0 else 'Unknown',
        'state_abb': 'nunique'
    }).round(2)
    
    pipeline_flow.columns = ['total_records', 'total_volume', 'receipt_count', 'primary_category', 'states_served']
    pipeline_flow = pipeline_flow.reset_index()
    pipeline_flow['delivery_count'] = pipeline_flow['total_records'] - pipeline_flow['receipt_count']
    pipeline_flow['receipt_ratio'] = (pipeline_flow['receipt_count'] / pipeline_flow['total_records'] * 100).round(1)
    pipeline_flow = pipeline_flow.sort_values('total_volume', ascending=False)
    
    # State flow analysis
    state_flow = df_analysis.groupby('state_abb').agg({
        'scheduled_quantity': ['count', 'sum'],
        'rec_del_sign': lambda x: (x == 1).sum(),
        'category_short': lambda x: x.mode().iloc[0] if len(x.mode()) > 0 else 'Unknown'
    }).round(2)
    
    state_flow.columns = ['total_records', 'total_volume', 'receipt_count', 'primary_category']
    state_flow = state_flow.reset_index()
    state_flow['delivery_count'] = state_flow['total_records'] - state_flow['receipt_count']
    state_flow['receipt_ratio'] = (state_flow['receipt_count'] / state_flow['total_records'] * 100).round(1)
    state_flow['net_flow'] = state_flow['receipt_count'] - state_flow['delivery_count']
    state_flow = state_flow.sort_values('total_volume', ascending=False)
    
    # Transaction flow metadata
    flow_metadata = {
        "analysis_timestamp": datetime.now().isoformat(),
        "phase": "2.3 - Transaction Flow",
        "flow_balance": {
            "total_transactions": int(total_transactions),
            "receipts": int(receipts),
            "deliveries": int(deliveries),
            "receipt_percentage": float(receipts/total_transactions*100),
            "delivery_percentage": float(deliveries/total_transactions*100),
            "flow_balance": "Balanced" if abs(receipts - deliveries) / total_transactions < 0.1 else "Imbalanced"
        },
        "category_analysis": {
            "total_categories": int(len(category_stats)),
            "top_category": category_stats.iloc[0]['category_short'],
            "top_category_volume": float(category_stats.iloc[0]['total_volume']),
            "most_receipt_heavy": category_stats.sort_values('receipt_ratio', ascending=False).iloc[0]['category_short'],
            "most_delivery_heavy": category_stats.sort_values('receipt_ratio', ascending=True).iloc[0]['category_short']
        },
        "volume_analysis": {
            "total_receipt_volume": float(volume_by_flow.loc['Receipt', 'sum']),
            "total_delivery_volume": float(volume_by_flow.loc['Delivery', 'sum']),
            "avg_receipt_volume": float(volume_by_flow.loc['Receipt', 'mean']),
            "avg_delivery_volume": float(volume_by_flow.loc['Delivery', 'mean'])
        }
    }
    
    # Save data files
    print(f"\n💾 Saving results to: {OUTPUT_DIR}")
    
    # Save analysis tables
    category_stats.to_csv(OUTPUT_DIR / "category_flow_analysis.csv", index=False)
    category_stats.to_excel(OUTPUT_DIR / "category_flow_analysis.xlsx", index=False)
    
    flow_category_cross.to_csv(OUTPUT_DIR / "flow_category_crosstab.csv", index=True)
    flow_category_cross.to_excel(OUTPUT_DIR / "flow_category_crosstab.xlsx", index=True)
    
    pipeline_flow.to_csv(OUTPUT_DIR / "pipeline_flow_analysis.csv", index=False)
    pipeline_flow.to_excel(OUTPUT_DIR / "pipeline_flow_analysis.xlsx", index=False)
    
    state_flow.to_csv(OUTPUT_DIR / "state_flow_analysis.csv", index=False)
    state_flow.to_excel(OUTPUT_DIR / "state_flow_analysis.xlsx", index=False)
    
    volume_by_flow.to_csv(OUTPUT_DIR / "volume_by_flow_direction.csv", index=True)
    volume_by_flow.to_excel(OUTPUT_DIR / "volume_by_flow_direction.xlsx", index=True)
    
    # Save metadata
    with open(OUTPUT_DIR / "flow_metadata.json", 'w') as f:
        json.dump(flow_metadata, f, indent=2)
    
    # Create visualizations
    print("📊 Creating transaction flow visualizations...")
    
    # 1. Receipt vs Delivery Balance
    plt.figure(figsize=(12, 8))
    
    # Overall balance pie chart
    plt.subplot(2, 2, 1)
    labels = ['Receipts', 'Deliveries']
    sizes = [receipts, deliveries]
    colors = ['lightgreen', 'lightcoral']
    wedges, texts, autotexts = plt.pie(sizes, labels=labels, autopct='%1.1f%%', 
                                      colors=colors, startangle=90)
    plt.title('Overall Transaction Flow Balance', fontsize=12, fontweight='bold')
    
    # Volume by flow direction
    plt.subplot(2, 2, 2)
    flow_volumes = [volume_by_flow.loc['Receipt', 'sum'] / 1e9, 
                   volume_by_flow.loc['Delivery', 'sum'] / 1e9]
    bars = plt.bar(['Receipts', 'Deliveries'], flow_volumes, 
                   color=['lightgreen', 'lightcoral'], alpha=0.7)
    plt.title('Volume by Flow Direction', fontsize=12, fontweight='bold')
    plt.ylabel('Volume (Billions)', fontsize=10)
    
    # Add value labels
    for i, bar in enumerate(bars):
        height = bar.get_height()
        plt.text(bar.get_x() + bar.get_width()/2., height + height*0.01,
                f'{height:.1f}B', ha='center', va='bottom', fontsize=11, fontweight='bold')
    
    # Average transaction size
    plt.subplot(2, 2, 3)
    avg_volumes = [volume_by_flow.loc['Receipt', 'mean'], 
                  volume_by_flow.loc['Delivery', 'mean']]
    bars = plt.bar(['Receipts', 'Deliveries'], avg_volumes, 
                   color=['lightgreen', 'lightcoral'], alpha=0.7)
    plt.title('Average Transaction Size', fontsize=12, fontweight='bold')
    plt.ylabel('Average Volume', fontsize=10)
    
    # Transaction count comparison
    plt.subplot(2, 2, 4)
    transaction_counts = [receipts / 1e6, deliveries / 1e6]
    bars = plt.bar(['Receipts', 'Deliveries'], transaction_counts, 
                   color=['lightgreen', 'lightcoral'], alpha=0.7)
    plt.title('Transaction Counts', fontsize=12, fontweight='bold')
    plt.ylabel('Transactions (Millions)', fontsize=10)
    
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "receipt_delivery_balance.png", dpi=150, bbox_inches='tight')
    plt.close()
    
    # 2. Category Flow Analysis
    plt.figure(figsize=(14, 8))
    
    # Category volume distribution
    plt.subplot(2, 2, 1)
    top_categories = category_stats.head(10)
    bars = plt.barh(range(len(top_categories)), top_categories['total_volume'] / 1e9, 
                    color='steelblue', alpha=0.7)
    plt.title('Top 10 Categories by Volume', fontsize=12, fontweight='bold')
    plt.xlabel('Volume (Billions)', fontsize=10)
    plt.yticks(range(len(top_categories)), top_categories['category_short'], rotation=0)
    
    # Category receipt ratios
    plt.subplot(2, 2, 2)
    receipt_categories = category_stats.sort_values('receipt_ratio', ascending=False).head(10)
    bars = plt.barh(range(len(receipt_categories)), receipt_categories['receipt_ratio'], 
                    color='darkgreen', alpha=0.7)
    plt.title('Top 10 Categories by Receipt Ratio', fontsize=12, fontweight='bold')
    plt.xlabel('Receipt Ratio (%)', fontsize=10)
    plt.yticks(range(len(receipt_categories)), receipt_categories['category_short'], rotation=0)
    
    # Category transaction counts
    plt.subplot(2, 2, 3)
    bars = plt.bar(range(len(top_categories)), top_categories['total_records'] / 1e6, 
                   color='purple', alpha=0.7)
    plt.title('Top 10 Categories by Transaction Count', fontsize=12, fontweight='bold')
    plt.ylabel('Transactions (Millions)', fontsize=10)
    plt.xticks(range(len(top_categories)), top_categories['category_short'], rotation=45)
    
    # Category geographic reach
    plt.subplot(2, 2, 4)
    bars = plt.bar(range(len(top_categories)), top_categories['unique_states'], 
                   color='orange', alpha=0.7)
    plt.title('Top 10 Categories by Geographic Reach', fontsize=12, fontweight='bold')
    plt.ylabel('Unique States', fontsize=10)
    plt.xticks(range(len(top_categories)), top_categories['category_short'], rotation=45)
    
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "category_flow_analysis.png", dpi=150, bbox_inches='tight')
    plt.close()
    
    # 3. Pipeline Flow Patterns
    plt.figure(figsize=(14, 8))
    top_pipelines = pipeline_flow.head(15)
    
    # Create scatter plot: Receipt ratio vs Volume
    plt.scatter(top_pipelines['receipt_ratio'], top_pipelines['total_volume'] / 1e9, 
                s=top_pipelines['states_served'] * 20, alpha=0.6, c=top_pipelines.index, cmap='viridis')
    plt.colorbar(label='Pipeline Rank')
    plt.title('Top 15 Pipeline Flow Patterns\nBubble Size = States Served, Color = Volume Rank', 
              fontsize=14, fontweight='bold')
    plt.xlabel('Receipt Ratio (%)', fontsize=12)
    plt.ylabel('Total Volume (Billions)', fontsize=12)
    
    # Annotate top pipelines
    for i, row in top_pipelines.head(5).iterrows():
        plt.annotate(row['pipeline_name'][:20] + '...', 
                    (row['receipt_ratio'], row['total_volume'] / 1e9),
                    xytext=(5, 5), textcoords='offset points', fontsize=8)
    
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "pipeline_flow_patterns.png", dpi=150, bbox_inches='tight')
    plt.close()
    
    # 4. State Flow Balance Analysis
    plt.figure(figsize=(14, 6))
    
    # Top receipt states
    plt.subplot(1, 2, 1)
    top_receipt_states = state_flow.sort_values('receipt_ratio', ascending=False).head(15)
    bars = plt.barh(range(len(top_receipt_states)), top_receipt_states['receipt_ratio'], 
                    color='darkgreen', alpha=0.7)
    plt.title('Top 15 States by Receipt Ratio\n(Gas Importing States)', fontsize=12, fontweight='bold')
    plt.xlabel('Receipt Ratio (%)', fontsize=10)
    plt.yticks(range(len(top_receipt_states)), top_receipt_states['state_abb'], rotation=0)
    
    # Top delivery states
    plt.subplot(1, 2, 2)
    top_delivery_states = state_flow.sort_values('receipt_ratio', ascending=True).head(15)
    delivery_ratios = 100 - top_delivery_states['receipt_ratio']
    bars = plt.barh(range(len(top_delivery_states)), delivery_ratios, 
                    color='darkred', alpha=0.7)
    plt.title('Top 15 States by Delivery Ratio\n(Gas Exporting States)', fontsize=12, fontweight='bold')
    plt.xlabel('Delivery Ratio (%)', fontsize=10)
    plt.yticks(range(len(top_delivery_states)), top_delivery_states['state_abb'], rotation=0)
    
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "state_flow_balance.png", dpi=150, bbox_inches='tight')
    plt.close()
    
    # 5. Flow Category Cross-Analysis
    if len(flow_category_cross) > 0:
        plt.figure(figsize=(12, 8))
        
        # Net flow by category
        plt.subplot(2, 1, 1)
        net_flows = flow_category_cross['Net_Flow'] / 1e9
        colors = ['red' if x < 0 else 'green' for x in net_flows]
        bars = plt.bar(range(len(net_flows)), net_flows, color=colors, alpha=0.7)
        plt.title('Net Flow by Category (Receipt - Delivery)\nPositive = Net Recipient, Negative = Net Provider', 
                  fontsize=12, fontweight='bold')
        plt.ylabel('Net Flow (Billions)', fontsize=10)
        plt.xticks(range(len(net_flows)), flow_category_cross.index, rotation=45)
        plt.axhline(y=0, color='black', linestyle='-', alpha=0.3)
        plt.grid(axis='y', alpha=0.3)
        
        # Volume composition by category
        plt.subplot(2, 1, 2)
        categories = flow_category_cross.index[:10]  # Top 10 categories
        receipt_vols = flow_category_cross.loc[categories, 'Receipt_Volume'] / 1e9
        delivery_vols = flow_category_cross.loc[categories, 'Delivery_Volume'] / 1e9
        
        x = np.arange(len(categories))
        width = 0.35
        
        plt.bar(x - width/2, receipt_vols, width, label='Receipts', color='lightgreen', alpha=0.7)
        plt.bar(x + width/2, delivery_vols, width, label='Deliveries', color='lightcoral', alpha=0.7)
        
        plt.title('Receipt vs Delivery Volume by Category (Top 10)', fontsize=12, fontweight='bold')
        plt.ylabel('Volume (Billions)', fontsize=10)
        plt.xticks(x, categories, rotation=45)
        plt.legend()
        plt.grid(axis='y', alpha=0.3)
        
        plt.tight_layout()
        plt.savefig(OUTPUT_DIR / "flow_category_cross_analysis.png", dpi=150, bbox_inches='tight')
        plt.close()
    
    # Generate comprehensive text summary
    summary_text = f"""
# Phase 2.3: Transaction Flow Analysis Results
Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}

## Executive Summary
The natural gas pipeline transaction flow analysis reveals {flow_metadata['flow_balance']['flow_balance'].lower()} flow patterns with {flow_metadata['flow_balance']['receipt_percentage']:.1f}% receipts and {flow_metadata['flow_balance']['delivery_percentage']:.1f}% deliveries across {flow_metadata['category_analysis']['total_categories']} transaction categories, indicating a well-functioning bidirectional pipeline network.

## Overall Flow Balance

### Transaction Distribution
- **Total Transactions**: {flow_metadata['flow_balance']['total_transactions']:,}
- **Receipts**: {flow_metadata['flow_balance']['receipts']:,} ({flow_metadata['flow_balance']['receipt_percentage']:.1f}%)
- **Deliveries**: {flow_metadata['flow_balance']['deliveries']:,} ({flow_metadata['flow_balance']['delivery_percentage']:.1f}%)
- **Flow Balance**: {flow_metadata['flow_balance']['flow_balance']}

### Volume Analysis
- **Total Receipt Volume**: {flow_metadata['volume_analysis']['total_receipt_volume']:,.0f} units
- **Total Delivery Volume**: {flow_metadata['volume_analysis']['total_delivery_volume']:,.0f} units
- **Average Receipt Size**: {flow_metadata['volume_analysis']['avg_receipt_volume']:,.0f} units
- **Average Delivery Size**: {flow_metadata['volume_analysis']['avg_delivery_volume']:,.0f} units

## Category Flow Analysis

### Transaction Categories by Volume
"""
    
    for i, row in category_stats.head(10).iterrows():
        rank = i + 1
        total_vol = category_stats['total_volume'].sum()
        share = (row['total_volume'] / total_vol) * 100
        summary_text += f"{rank}. **{row['category_short']}**: {row['total_volume']:,.0f} units ({share:.1f}% of total)\n"
    
    summary_text += f"""

### Category Flow Characteristics
- **Most Receipt-Heavy**: {flow_metadata['category_analysis']['most_receipt_heavy']}
- **Most Delivery-Heavy**: {flow_metadata['category_analysis']['most_delivery_heavy']}
- **Leading Category**: {flow_metadata['category_analysis']['top_category']} ({flow_metadata['category_analysis']['top_category_volume']:,.0f} units)

### Category Receipt/Delivery Patterns
"""
    
    for _, row in category_stats.head(5).iterrows():
        summary_text += f"- **{row['category_short']}**: {row['receipt_ratio']:.1f}% receipts, {100-row['receipt_ratio']:.1f}% deliveries\n"
    
    summary_text += f"""

## Pipeline Flow Patterns

### Top 10 Pipelines by Flow Volume
"""
    
    for i, row in pipeline_flow.head(10).iterrows():
        rank = i + 1
        summary_text += f"{rank}. **{row['pipeline_name'][:50]}**: {row['total_volume']:,.0f} units ({row['receipt_ratio']:.1f}% receipts)\n"
    
    # Identify flow specialization
    receipt_heavy_pipelines = pipeline_flow[pipeline_flow['receipt_ratio'] > 70].head(3)
    delivery_heavy_pipelines = pipeline_flow[pipeline_flow['receipt_ratio'] < 30].head(3)
    
    if len(receipt_heavy_pipelines) > 0:
        summary_text += f"""

### Receipt-Specialized Pipelines (>70% receipts)
"""
        for _, row in receipt_heavy_pipelines.iterrows():
            summary_text += f"- **{row['pipeline_name'][:50]}**: {row['receipt_ratio']:.1f}% receipts\n"
    
    if len(delivery_heavy_pipelines) > 0:
        summary_text += f"""

### Delivery-Specialized Pipelines (>70% deliveries)
"""
        for _, row in delivery_heavy_pipelines.iterrows():
            summary_text += f"- **{row['pipeline_name'][:50]}**: {100-row['receipt_ratio']:.1f}% deliveries\n"
    
    summary_text += f"""

## State Flow Balance Analysis

### Top Gas-Importing States (High Receipt Ratio)
"""
    
    top_importers = state_flow.sort_values('receipt_ratio', ascending=False).head(5)
    for _, row in top_importers.iterrows():
        summary_text += f"- **{row['state_abb']}**: {row['receipt_ratio']:.1f}% receipts ({row['total_volume']:,.0f} total volume)\n"
    
    summary_text += f"""

### Top Gas-Exporting States (High Delivery Ratio)
"""
    
    top_exporters = state_flow.sort_values('receipt_ratio', ascending=True).head(5)
    for _, row in top_exporters.iterrows():
        delivery_ratio = 100 - row['receipt_ratio']
        summary_text += f"- **{row['state_abb']}**: {delivery_ratio:.1f}% deliveries ({row['total_volume']:,.0f} total volume)\n"
    
    # Net flow analysis
    net_importers = state_flow[state_flow['net_flow'] > 0].sort_values('net_flow', ascending=False).head(3)
    net_exporters = state_flow[state_flow['net_flow'] < 0].sort_values('net_flow', ascending=True).head(3)
    
    if len(net_importers) > 0:
        summary_text += f"""

### Largest Net Gas Importers
"""
        for _, row in net_importers.iterrows():
            summary_text += f"- **{row['state_abb']}**: +{row['net_flow']:,.0f} net receipts\n"
    
    if len(net_exporters) > 0:
        summary_text += f"""

### Largest Net Gas Exporters
"""
        for _, row in net_exporters.iterrows():
            summary_text += f"- **{row['state_abb']}**: {row['net_flow']:,.0f} net deliveries\n"
    
    summary_text += f"""

## Key Transaction Flow Insights

### Flow Balance Characteristics
1. **System Balance**: {flow_metadata['flow_balance']['flow_balance']} overall flow with nearly equal receipts and deliveries
2. **Bidirectional Network**: Pipeline system efficiently handles both directions of gas flow
3. **Category Specialization**: Different categories show distinct receipt/delivery patterns
4. **Geographic Specialization**: Clear patterns of gas-importing vs gas-exporting states

### Business Implications
1. **Market Efficiency**: Balanced flows indicate efficient gas distribution and market clearing
2. **Infrastructure Utilization**: Bidirectional capability maximizes pipeline asset utilization
3. **Supply Chain Flexibility**: Network can adapt to changing supply/demand patterns
4. **Regional Specialization**: Geographic flow patterns reflect resource distribution and demand centers

### Operational Patterns
1. **Category Functions**: LDC, Production, and Interconnect categories serve distinct market roles
2. **Pipeline Specialization**: Some pipelines focus on specific flow directions based on market position
3. **State Roles**: Clear differentiation between gas-producing and gas-consuming states
4. **Network Resilience**: Multiple flow paths and directions provide operational redundancy

## Recommendations for Subsequent Analysis

### Phase 3.1 Volume Pattern Priorities
1. **Volume Distribution**: Analyze transaction size patterns by flow direction and category
2. **Capacity Analysis**: Compare flow volumes to pipeline capacity and utilization rates
3. **Peak Flow Analysis**: Identify high-volume periods and capacity constraints

### Phase 3.2 Temporal Pattern Priorities
1. **Seasonal Flow Patterns**: Examine how receipt/delivery balance changes seasonally
2. **Daily Flow Cycles**: Analyze intraday patterns in gas flow directions
3. **Flow Trend Analysis**: Track changes in flow patterns over time

### Analysis Considerations
1. **Market Dynamics**: Flow patterns reflect underlying supply/demand economics
2. **Infrastructure Constraints**: Physical pipeline capacity limits affect flow patterns
3. **Regulatory Framework**: FERC rules influence pipeline access and flow patterns
4. **Economic Geography**: Flow patterns correlate with industrial activity and population centers

---
*This analysis represents Phase 2.3 of the 6-phase EDA framework for natural gas pipeline data analytics.*
"""
    
    with open(OUTPUT_DIR / "transaction_flow_summary.md", 'w') as f:
        f.write(summary_text)
    
    # Print summary to console
    print("\n" + "="*60)
    print("🔄 PHASE 2.3 ANALYSIS COMPLETE")
    print("="*60)
    print(f"✅ Flow Balance: {flow_metadata['flow_balance']['receipt_percentage']:.1f}% receipts, {flow_metadata['flow_balance']['delivery_percentage']:.1f}% deliveries")
    print(f"✅ Transaction Categories: {flow_metadata['category_analysis']['total_categories']} categories")
    print(f"✅ Leading Category: {flow_metadata['category_analysis']['top_category']}")
    print(f"✅ Most Receipt-Heavy: {flow_metadata['category_analysis']['most_receipt_heavy']}")
    print(f"✅ Most Delivery-Heavy: {flow_metadata['category_analysis']['most_delivery_heavy']}")
    print(f"\n📁 All results saved to: {OUTPUT_DIR}")
    print(f"📄 Files created:")
    print(f"   - category_flow_analysis.csv/xlsx (category analysis)")
    print(f"   - flow_category_crosstab.csv/xlsx (cross-tabulation)")
    print(f"   - pipeline_flow_analysis.csv/xlsx (pipeline flow patterns)")
    print(f"   - state_flow_analysis.csv/xlsx (state flow balance)")
    print(f"   - volume_by_flow_direction.csv/xlsx (volume analysis)")
    print(f"   - flow_metadata.json (analysis metadata)")
    print(f"   - transaction_flow_summary.md (comprehensive text summary)")
    print(f"   - receipt_delivery_balance.png")
    print(f"   - category_flow_analysis.png")
    print(f"   - pipeline_flow_patterns.png")
    print(f"   - state_flow_balance.png")
    if len(flow_category_cross) > 0:
        print(f"   - flow_category_cross_analysis.png")
    
    return category_stats, pipeline_flow, state_flow, flow_category_cross, flow_metadata

if __name__ == "__main__":
    category_stats, pipeline_flow, state_flow, flow_category_cross, flow_metadata = analyze_transaction_flow()
