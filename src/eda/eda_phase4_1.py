#!/usr/bin/env python3
"""
Phase 4.1: Cross-Variable Relationships Tool
Analytics Orchestration System - Natural Gas Pipeline Data

Provides comprehensive cross-variable relationship analysis including:
- Volume vs pipeline company correlations
- Geographic concentration vs volume analysis
- Receipt/delivery balance by region
- Cross-categorical relationship analysis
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
from scipy import stats
from scipy.stats import pearsonr, spearmanr
import calendar
warnings.filterwarnings('ignore')

# Configuration (canonical-first)
DATA_FILE = get_canonical_data_file()
OUTPUT_DIR = results_dir() / "eda/phase4-1_cross_relationships"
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

def analyze_cross_variable_relationships():
    """Phase 4.1: Complete cross-variable relationship analysis."""
    
    print("🔗 Phase 4.1: Cross-Variable Relationships Tool")
    print("=" * 60)
    
    # Load data
    print(f"📁 Loading data from: {DATA_FILE}")
    df = pd.read_parquet(DATA_FILE)
    
    # Exclude non-analytical columns
    excluded_cols = ['latitude', 'longitude', 'country_name']
    analytical_cols = [col for col in df.columns if col not in excluded_cols]
    df = df[analytical_cols].copy()
    
    # Convert date and clean data
    df['eff_gas_day'] = pd.to_datetime(df['eff_gas_day'])
    df = df.dropna(subset=['scheduled_quantity'])
    
    print(f"📊 Dataset: {len(df):,} records × {len(df.columns)} analytical columns")
    
    # Add derived features
    df['year'] = df['eff_gas_day'].dt.year
    df['month'] = df['eff_gas_day'].dt.month
    df['quarter'] = df['eff_gas_day'].dt.quarter
    df['abs_volume'] = df['scheduled_quantity'].abs()
    df['is_receipt'] = (df['rec_del_sign'] == 1).astype(int)
    df['is_delivery'] = (df['rec_del_sign'] == -1).astype(int)
    
    # Initialize results
    results = {}
    metadata = {
        'phase': '4.1',
        'title': 'Cross-Variable Relationships Analysis',
        'generated_at': datetime.now().isoformat(),
        'total_records': len(df),
        'analysis_focus': 'correlations and relationships between variables'
    }
    
    # 1. Pipeline Company vs Volume Analysis
    print("\n1️⃣ Pipeline Company vs Volume Analysis")
    
    pipeline_analysis = df.groupby('pipeline_name').agg({
        'scheduled_quantity': ['count', 'sum', 'mean', 'median', 'std'],
        'abs_volume': ['sum', 'mean'],
        'is_receipt': 'sum',
        'is_delivery': 'sum',
        'loc_name': 'nunique',
        'state_abb': 'nunique'
    }).round(2)
    
    # Flatten column names
    pipeline_analysis.columns = [
        'transaction_count', 'total_volume', 'mean_volume', 'median_volume', 'std_volume',
        'total_abs_volume', 'mean_abs_volume', 'receipt_count', 'delivery_count',
        'unique_locations', 'unique_states'
    ]
    
    # Add derived metrics
    pipeline_analysis['receipt_ratio'] = pipeline_analysis['receipt_count'] / pipeline_analysis['transaction_count']
    pipeline_analysis['delivery_ratio'] = pipeline_analysis['delivery_count'] / pipeline_analysis['transaction_count']
    pipeline_analysis['volume_per_location'] = pipeline_analysis['total_abs_volume'] / pipeline_analysis['unique_locations']
    pipeline_analysis['geographic_spread'] = pipeline_analysis['unique_states']
    
    # Sort by total absolute volume
    pipeline_analysis = pipeline_analysis.sort_values('total_abs_volume', ascending=False)
    
    # Save top 30 pipelines
    top_pipelines = pipeline_analysis.head(30).copy()
    top_pipelines.to_csv(OUTPUT_DIR / "pipeline_volume_relationships.csv")
    top_pipelines.to_excel(OUTPUT_DIR / "pipeline_volume_relationships.xlsx")
    
    print(f"   Analyzed {len(pipeline_analysis)} pipeline companies")
    print(f"   Top pipeline by volume: {top_pipelines.index[0]}")
    print(f"   Volume concentration (top 10): {(top_pipelines.head(10)['total_abs_volume'].sum() / pipeline_analysis['total_abs_volume'].sum() * 100):.1f}%")
    
    # 2. Geographic Concentration vs Volume
    print("\n2️⃣ Geographic Concentration vs Volume Analysis")
    
    state_analysis = df.groupby('state_abb').agg({
        'scheduled_quantity': ['count', 'sum', 'mean'],
        'abs_volume': ['sum', 'mean'],
        'pipeline_name': 'nunique',
        'loc_name': 'nunique',
        'is_receipt': 'sum',
        'is_delivery': 'sum'
    }).round(2)
    
    state_analysis.columns = [
        'transaction_count', 'total_volume', 'mean_volume',
        'total_abs_volume', 'mean_abs_volume', 'unique_pipelines',
        'unique_locations', 'receipt_count', 'delivery_count'
    ]
    
    # Add derived metrics
    state_analysis['receipt_ratio'] = state_analysis['receipt_count'] / state_analysis['transaction_count']
    state_analysis['delivery_ratio'] = state_analysis['delivery_count'] / state_analysis['transaction_count']
    state_analysis['net_flow'] = state_analysis['receipt_count'] - state_analysis['delivery_count']
    state_analysis['pipeline_density'] = state_analysis['unique_pipelines'] / state_analysis['unique_locations']
    state_analysis['volume_per_pipeline'] = state_analysis['total_abs_volume'] / state_analysis['unique_pipelines']
    
    # Sort by total absolute volume
    state_analysis = state_analysis.sort_values('total_abs_volume', ascending=False)
    state_analysis.to_csv(OUTPUT_DIR / "state_volume_relationships.csv")
    state_analysis.to_excel(OUTPUT_DIR / "state_volume_relationships.xlsx")
    
    print(f"   Analyzed {len(state_analysis)} states")
    print(f"   Top state by volume: {state_analysis.index[0]}")
    print(f"   Geographic concentration (top 5): {(state_analysis.head(5)['total_abs_volume'].sum() / state_analysis['total_abs_volume'].sum() * 100):.1f}%")
    
    # 3. Category vs Volume Relationships
    print("\n3️⃣ Category vs Volume Relationships")
    
    category_analysis = df.groupby('category_short').agg({
        'scheduled_quantity': ['count', 'sum', 'mean', 'median'],
        'abs_volume': ['sum', 'mean'],
        'pipeline_name': 'nunique',
        'state_abb': 'nunique',
        'is_receipt': 'sum',
        'is_delivery': 'sum'
    }).round(2)
    
    category_analysis.columns = [
        'transaction_count', 'total_volume', 'mean_volume', 'median_volume',
        'total_abs_volume', 'mean_abs_volume', 'unique_pipelines',
        'unique_states', 'receipt_count', 'delivery_count'
    ]
    
    # Add derived metrics
    category_analysis['receipt_ratio'] = category_analysis['receipt_count'] / category_analysis['transaction_count']
    category_analysis['delivery_ratio'] = category_analysis['delivery_count'] / category_analysis['transaction_count']
    category_analysis['geographic_spread'] = category_analysis['unique_states']
    
    category_analysis = category_analysis.sort_values('total_abs_volume', ascending=False)
    category_analysis.to_csv(OUTPUT_DIR / "category_volume_relationships.csv")
    category_analysis.to_excel(OUTPUT_DIR / "category_volume_relationships.xlsx")
    
    print(f"   Analyzed {len(category_analysis)} categories")
    print(f"   Top category by volume: {category_analysis.index[0]}")
    
    # 4. Temporal vs Volume Correlations
    print("\n4️⃣ Temporal vs Volume Correlations")
    
    # Monthly volume patterns
    monthly_volume = df.groupby(['year', 'month'])['abs_volume'].sum().reset_index()
    monthly_volume['date'] = pd.to_datetime(monthly_volume[['year', 'month']].assign(day=1))
    monthly_volume = monthly_volume.sort_values('date')
    
    # Calculate correlations with time
    monthly_volume['month_number'] = range(len(monthly_volume))
    time_correlation = pearsonr(monthly_volume['month_number'], monthly_volume['abs_volume'])
    
    # Seasonal correlations
    seasonal_data = df.groupby('month')['abs_volume'].mean()
    month_numbers = seasonal_data.index
    seasonal_correlation = pearsonr(month_numbers, seasonal_data.values)
    
    temporal_correlations = {
        'time_trend_correlation': time_correlation[0],
        'time_trend_p_value': time_correlation[1],
        'seasonal_correlation': seasonal_correlation[0],
        'seasonal_p_value': seasonal_correlation[1]
    }
    
    results['temporal_correlations'] = temporal_correlations
    
    print(f"   Time trend correlation: {time_correlation[0]:.3f} (p={time_correlation[1]:.3f})")
    print(f"   Seasonal correlation: {seasonal_correlation[0]:.3f} (p={seasonal_correlation[1]:.3f})")
    
    # 5. Correlation Matrix Analysis
    print("\n5️⃣ Correlation Matrix Analysis")
    
    # Create numerical features for correlation
    correlation_data = df.groupby(['pipeline_name', 'state_abb', 'category_short']).agg({
        'abs_volume': ['sum', 'mean', 'count'],
        'is_receipt': 'sum',
        'is_delivery': 'sum',
        'loc_name': 'nunique'
    }).reset_index()
    
    correlation_data.columns = [
        'pipeline_name', 'state_abb', 'category_short',
        'total_volume', 'mean_volume', 'transaction_count',
        'receipt_count', 'delivery_count', 'unique_locations'
    ]
    
    # Add derived features
    correlation_data['receipt_ratio'] = correlation_data['receipt_count'] / correlation_data['transaction_count']
    correlation_data['volume_per_transaction'] = correlation_data['total_volume'] / correlation_data['transaction_count']
    correlation_data['volume_per_location'] = correlation_data['total_volume'] / correlation_data['unique_locations']
    
    # Select numerical columns for correlation
    numerical_cols = [
        'total_volume', 'mean_volume', 'transaction_count',
        'receipt_count', 'delivery_count', 'unique_locations',
        'receipt_ratio', 'volume_per_transaction', 'volume_per_location'
    ]
    
    correlation_matrix = correlation_data[numerical_cols].corr()
    correlation_matrix.to_csv(OUTPUT_DIR / "correlation_matrix.csv")
    correlation_matrix.to_excel(OUTPUT_DIR / "correlation_matrix.xlsx")
    
    # Plot correlation heatmap
    plt.figure(figsize=(12, 10))
    mask = np.triu(np.ones_like(correlation_matrix, dtype=bool))
    sns.heatmap(correlation_matrix, mask=mask, annot=True, cmap='coolwarm', center=0,
                square=True, fmt='.2f', cbar_kws={"shrink": .8})
    plt.title('Cross-Variable Correlation Matrix')
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "correlation_heatmap.png", dpi=150, bbox_inches='tight')
    plt.close()

    # 4.1-extra: Top entities by scheduled quantity
    if 'entity_id' in df.columns and 'scheduled_quantity' in df.columns:
        top_entities = (
            df.groupby(["entity_id", df.get("entity_name_canonical", pd.Series(index=df.index))])['scheduled_quantity']
              .sum()
              .sort_values(ascending=False)
              .head(50)
              .reset_index()
        )
        top_entities.columns = ['entity_id', 'entity_name_canonical', 'scheduled_quantity']
        top_entities.to_csv(OUTPUT_DIR / "top_entities_by_volume.csv", index=False)
        plt.figure(figsize=(12, 8))
        sns.barplot(data=top_entities.head(20), x='scheduled_quantity', y='entity_name_canonical', color='steelblue')
        plt.title('Top 20 Entities by Scheduled Quantity')
        plt.xlabel('Scheduled quantity')
        plt.ylabel('Entity (canonical)')
        plt.tight_layout()
        plt.savefig(OUTPUT_DIR / 'top_entities_by_volume.png', dpi=200)
        plt.close()
    
    # 6. Pipeline Size vs Geographic Spread
    print("\n6️⃣ Pipeline Size vs Geographic Spread Analysis")
    
    # Analyze relationship between pipeline volume and geographic spread
    pipeline_geo = pipeline_analysis[['total_abs_volume', 'unique_states', 'unique_locations', 'receipt_ratio']].copy()
    pipeline_geo = pipeline_geo[pipeline_geo['total_abs_volume'] > 0]
    
    # Calculate correlations
    volume_states_corr = pearsonr(pipeline_geo['total_abs_volume'], pipeline_geo['unique_states'])
    volume_locations_corr = pearsonr(pipeline_geo['total_abs_volume'], pipeline_geo['unique_locations'])
    states_locations_corr = pearsonr(pipeline_geo['unique_states'], pipeline_geo['unique_locations'])
    
    geographic_correlations = {
        'volume_states_correlation': volume_states_corr[0],
        'volume_states_p_value': volume_states_corr[1],
        'volume_locations_correlation': volume_locations_corr[0],
        'volume_locations_p_value': volume_locations_corr[1],
        'states_locations_correlation': states_locations_corr[0],
        'states_locations_p_value': states_locations_corr[1]
    }
    
    results['geographic_correlations'] = geographic_correlations
    
    print(f"   Volume vs States correlation: {volume_states_corr[0]:.3f} (p={volume_states_corr[1]:.3f})")
    print(f"   Volume vs Locations correlation: {volume_locations_corr[0]:.3f} (p={volume_locations_corr[1]:.3f})")
    
    # Plot scatter plots
    fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(15, 12))
    
    # Volume vs States
    ax1.scatter(pipeline_geo['total_abs_volume'], pipeline_geo['unique_states'], alpha=0.6)
    ax1.set_xlabel('Total Volume')
    ax1.set_ylabel('Number of States')
    ax1.set_title('Pipeline Volume vs Geographic Spread (States)')
    ax1.set_xscale('log')
    
    # Volume vs Locations
    ax2.scatter(pipeline_geo['total_abs_volume'], pipeline_geo['unique_locations'], alpha=0.6)
    ax2.set_xlabel('Total Volume')
    ax2.set_ylabel('Number of Locations')
    ax2.set_title('Pipeline Volume vs Infrastructure (Locations)')
    ax2.set_xscale('log')
    
    # States vs Locations
    ax3.scatter(pipeline_geo['unique_states'], pipeline_geo['unique_locations'], alpha=0.6)
    ax3.set_xlabel('Number of States')
    ax3.set_ylabel('Number of Locations')
    ax3.set_title('Geographic Spread vs Infrastructure Density')
    
    # Receipt Ratio vs Volume
    ax4.scatter(pipeline_geo['total_abs_volume'], pipeline_geo['receipt_ratio'], alpha=0.6)
    ax4.set_xlabel('Total Volume')
    ax4.set_ylabel('Receipt Ratio')
    ax4.set_title('Pipeline Volume vs Receipt/Delivery Balance')
    ax4.set_xscale('log')
    
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "cross_variable_scatter_plots.png", dpi=150, bbox_inches='tight')
    plt.close()
    
    # 7. Regional Flow Balance Analysis
    print("\n7️⃣ Regional Flow Balance Analysis")
    
    # Define regions (simplified)
    region_mapping = {
        'TX': 'Southwest', 'LA': 'Southwest', 'OK': 'Southwest', 'AR': 'Southwest',
        'PA': 'Northeast', 'NY': 'Northeast', 'NJ': 'Northeast', 'CT': 'Northeast', 'MA': 'Northeast',
        'CA': 'West', 'WA': 'West', 'OR': 'West', 'NV': 'West', 'AZ': 'West',
        'IL': 'Midwest', 'IN': 'Midwest', 'OH': 'Midwest', 'MI': 'Midwest', 'WI': 'Midwest',
        'FL': 'Southeast', 'GA': 'Southeast', 'NC': 'Southeast', 'SC': 'Southeast', 'VA': 'Southeast'
    }
    
    # Add region column
    df['region'] = df['state_abb'].map(region_mapping).fillna('Other')
    
    regional_analysis = df.groupby('region').agg({
        'scheduled_quantity': ['count', 'sum'],
        'abs_volume': 'sum',
        'is_receipt': 'sum',
        'is_delivery': 'sum',
        'pipeline_name': 'nunique',
        'state_abb': 'nunique'
    }).round(2)
    
    regional_analysis.columns = [
        'transaction_count', 'total_volume', 'total_abs_volume',
        'receipt_count', 'delivery_count', 'unique_pipelines', 'unique_states'
    ]
    
    # Calculate flow balance
    regional_analysis['net_flow'] = regional_analysis['receipt_count'] - regional_analysis['delivery_count']
    regional_analysis['receipt_ratio'] = regional_analysis['receipt_count'] / regional_analysis['transaction_count']
    regional_analysis['flow_balance'] = regional_analysis['net_flow'] / regional_analysis['transaction_count']
    
    regional_analysis = regional_analysis.sort_values('total_abs_volume', ascending=False)
    regional_analysis.to_csv(OUTPUT_DIR / "regional_flow_balance.csv")
    regional_analysis.to_excel(OUTPUT_DIR / "regional_flow_balance.xlsx")
    
    print(f"   Analyzed {len(regional_analysis)} regions")
    for region in regional_analysis.index:
        flow_type = "Net Exporter" if regional_analysis.loc[region, 'net_flow'] > 0 else "Net Importer"
        print(f"   {region}: {flow_type} ({regional_analysis.loc[region, 'flow_balance']:.3f} balance)")
    
    # Plot regional analysis
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6))
    
    # Regional volume
    ax1.bar(regional_analysis.index, regional_analysis['total_abs_volume'], alpha=0.7, edgecolor='black')
    ax1.set_xlabel('Region')
    ax1.set_ylabel('Total Volume')
    ax1.set_title('Total Volume by Region')
    ax1.tick_params(axis='x', rotation=45)
    
    # Regional flow balance
    colors = ['green' if x > 0 else 'red' for x in regional_analysis['flow_balance']]
    ax2.bar(regional_analysis.index, regional_analysis['flow_balance'], alpha=0.7, color=colors, edgecolor='black')
    ax2.set_xlabel('Region')
    ax2.set_ylabel('Flow Balance (Receipt - Delivery)')
    ax2.set_title('Regional Flow Balance')
    ax2.axhline(y=0, color='black', linestyle='-', alpha=0.3)
    ax2.tick_params(axis='x', rotation=45)
    
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "regional_flow_analysis.png", dpi=150, bbox_inches='tight')
    plt.close()
    
    # 8. Save comprehensive results
    print("\n8️⃣ Saving Results")
    
    # Save metadata
    with open(OUTPUT_DIR / "cross_variable_metadata.json", 'w') as f:
        json.dump(metadata, f, indent=2, default=str)
    
    # Save complete results
    with open(OUTPUT_DIR / "cross_variable_results.json", 'w') as f:
        json.dump(results, f, indent=2, default=str)
    
    # Create summary report
    summary_report = f"""# Phase 4.1: Cross-Variable Relationships Analysis Summary

## Overview
- **Total Records**: {len(df):,}
- **Analysis Date**: {datetime.now().strftime('%Y-%m-%d %H:%M')}
- **Variables Analyzed**: Pipeline companies, states, categories, temporal patterns

## Key Findings

### Pipeline Company Relationships
- **Companies Analyzed**: {len(pipeline_analysis)}
- **Top Company**: {top_pipelines.index[0]}
- **Market Concentration**: Top 10 companies control {(top_pipelines.head(10)['total_abs_volume'].sum() / pipeline_analysis['total_abs_volume'].sum() * 100):.1f}% of volume

### Geographic Relationships
- **States Analyzed**: {len(state_analysis)}
- **Top State**: {state_analysis.index[0]}
- **Geographic Concentration**: Top 5 states control {(state_analysis.head(5)['total_abs_volume'].sum() / state_analysis['total_abs_volume'].sum() * 100):.1f}% of volume

### Category Relationships
- **Categories Analyzed**: {len(category_analysis)}
- **Top Category**: {category_analysis.index[0]}

### Temporal Correlations
- **Time Trend**: {temporal_correlations['time_trend_correlation']:.3f} correlation (p={temporal_correlations['time_trend_p_value']:.3f})
- **Seasonal Pattern**: {temporal_correlations['seasonal_correlation']:.3f} correlation (p={temporal_correlations['seasonal_p_value']:.3f})

### Geographic Correlations
- **Volume vs States**: {geographic_correlations['volume_states_correlation']:.3f} correlation
- **Volume vs Locations**: {geographic_correlations['volume_locations_correlation']:.3f} correlation
- **States vs Locations**: {geographic_correlations['states_locations_correlation']:.3f} correlation

### Regional Flow Balance
"""
    
    for region in regional_analysis.index:
        flow_type = "Net Exporter" if regional_analysis.loc[region, 'net_flow'] > 0 else "Net Importer"
        summary_report += f"- **{region}**: {flow_type} (balance: {regional_analysis.loc[region, 'flow_balance']:.3f})\n"
    
    summary_report += f"""
## Business Implications

### Market Structure
- **Pipeline Concentration**: {'High' if (top_pipelines.head(10)['total_abs_volume'].sum() / pipeline_analysis['total_abs_volume'].sum() * 100) > 70 else 'Moderate'} concentration with top 10 companies controlling {(top_pipelines.head(10)['total_abs_volume'].sum() / pipeline_analysis['total_abs_volume'].sum() * 100):.1f}% of market
- **Geographic Distribution**: {'Concentrated' if (state_analysis.head(5)['total_abs_volume'].sum() / state_analysis['total_abs_volume'].sum() * 100) > 60 else 'Distributed'} geographic pattern

### Operational Insights
- **Scale Relationships**: {'Strong' if geographic_correlations['volume_locations_correlation'] > 0.7 else 'Moderate' if geographic_correlations['volume_locations_correlation'] > 0.4 else 'Weak'} correlation between volume and infrastructure
- **Geographic Efficiency**: {'Efficient' if geographic_correlations['states_locations_correlation'] > 0.8 else 'Standard'} state-to-location ratio

### Strategic Considerations
- **Market Entry**: High-volume states offer largest market opportunities
- **Infrastructure Investment**: Strong volume-location correlation supports capacity expansion
- **Regional Strategy**: Flow balance patterns indicate supply/demand regional specialization

## Files Generated
- `correlation_heatmap.png` - Cross-variable correlation matrix
- `cross_variable_scatter_plots.png` - Volume vs geographic relationships
- `regional_flow_analysis.png` - Regional volume and flow balance
- `pipeline_volume_relationships.csv/xlsx` - Pipeline company analysis
- `state_volume_relationships.csv/xlsx` - State-level relationships
- `category_volume_relationships.csv/xlsx` - Category analysis
- `regional_flow_balance.csv/xlsx` - Regional flow balance data
- `correlation_matrix.csv/xlsx` - Numerical correlation matrix
- `cross_variable_metadata.json` - Analysis metadata
- `cross_variable_results.json` - Complete results data

## Next Steps
- Investigate network topology and hub identification (Phase 4.2)
- Analyze anomalies in high-correlation relationships (Phase 5.1)
- Develop predictive models based on identified relationships
"""
    
    with open(OUTPUT_DIR / "cross_variable_summary.md", 'w') as f:
        f.write(summary_report)
    
    print(f"✅ Phase 4.1 Complete! Results saved to: {OUTPUT_DIR}")
    print(f"📊 Generated {len(list(OUTPUT_DIR.glob('*')))} output files")
    
    return results

if __name__ == "__main__":
    analyze_cross_variable_relationships()
