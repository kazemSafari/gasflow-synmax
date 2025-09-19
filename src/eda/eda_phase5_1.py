#!/usr/bin/env python3
"""
Phase 5.1: Anomaly Detection Tool
Analytics Orchestration System - Natural Gas Pipeline Data

Provides comprehensive anomaly detection including:
- Volume spike/drop detection
- Missing data pattern analysis
- Operational disruption identification
- Statistical outlier detection
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
from src.utils.paths import get_repo_root, results_dir, get_canonical_data_file
import json
from datetime import datetime, timedelta
import warnings
from scipy import stats
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler
warnings.filterwarnings('ignore')

# Configuration (canonical-first)
DATA_FILE = get_canonical_data_file()
OUTPUT_DIR = results_dir() / "eda/phase5-1_anomaly_detection"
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

def detect_anomalies():
    """Phase 5.1: Complete anomaly detection analysis."""
    
    print("🚨 Phase 5.1: Anomaly Detection Tool")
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
    df['abs_volume'] = df['scheduled_quantity'].abs()
    
    print(f"📊 Dataset: {len(df):,} records × {len(df.columns)} analytical columns")
    
    # Initialize results
    results = {}
    metadata = {
        'phase': '5.1',
        'title': 'Anomaly Detection Analysis',
        'generated_at': datetime.now().isoformat(),
        'total_records': len(df),
        'analysis_focus': 'volume spikes, drops, and operational disruptions'
    }
    
    # 1. Volume Spike Detection
    print("\n1️⃣ Volume Spike Detection")
    
    # Daily volume aggregation
    daily_volumes = df.groupby('eff_gas_day')['abs_volume'].sum().reset_index()
    daily_volumes = daily_volumes.sort_values('eff_gas_day')
    
    # Calculate rolling statistics
    daily_volumes['rolling_mean'] = daily_volumes['abs_volume'].rolling(window=30, center=True).mean()
    daily_volumes['rolling_std'] = daily_volumes['abs_volume'].rolling(window=30, center=True).std()
    daily_volumes['z_score'] = (daily_volumes['abs_volume'] - daily_volumes['rolling_mean']) / daily_volumes['rolling_std']
    
    # Identify spikes (z-score > 3)
    volume_spikes = daily_volumes[abs(daily_volumes['z_score']) > 3].copy()
    volume_spikes['anomaly_type'] = volume_spikes['z_score'].apply(lambda x: 'Spike' if x > 0 else 'Drop')
    
    volume_spikes.to_csv(OUTPUT_DIR / "volume_anomalies.csv", index=False)
    volume_spikes.to_excel(OUTPUT_DIR / "volume_anomalies.xlsx", index=False)
    
    print(f"   Detected {len(volume_spikes)} volume anomalies")
    print(f"   Spikes: {len(volume_spikes[volume_spikes['anomaly_type'] == 'Spike'])}")
    print(f"   Drops: {len(volume_spikes[volume_spikes['anomaly_type'] == 'Drop'])}")
    
    # 2. Missing Data Pattern Analysis
    print("\n2️⃣ Missing Data Pattern Analysis")
    
    # Analyze missing data patterns
    missing_analysis = df.isnull().sum().to_frame('missing_count')
    missing_analysis['missing_percentage'] = (missing_analysis['missing_count'] / len(df)) * 100
    missing_analysis = missing_analysis.sort_values('missing_percentage', ascending=False)
    
    # Temporal missing data patterns
    daily_missing = df.groupby('eff_gas_day').apply(lambda x: x.isnull().sum())
    
    missing_analysis.to_csv(OUTPUT_DIR / "missing_data_analysis.csv")
    missing_analysis.to_excel(OUTPUT_DIR / "missing_data_analysis.xlsx")
    
    print(f"   Columns with missing data: {len(missing_analysis[missing_analysis['missing_count'] > 0])}")
    print(f"   Highest missing percentage: {missing_analysis.iloc[0].name} ({missing_analysis.iloc[0]['missing_percentage']:.1f}%)")
    
    # 3. Pipeline-Level Anomaly Detection
    print("\n3️⃣ Pipeline-Level Anomaly Detection")
    
    # Analyze pipeline volume patterns
    pipeline_daily = df.groupby(['pipeline_name', 'eff_gas_day'])['abs_volume'].sum().reset_index()
    
    pipeline_anomalies = []
    for pipeline in pipeline_daily['pipeline_name'].unique():
        pipeline_data = pipeline_daily[pipeline_daily['pipeline_name'] == pipeline].copy()
        if len(pipeline_data) > 30:  # Minimum data for analysis
            pipeline_data['rolling_mean'] = pipeline_data['abs_volume'].rolling(window=14, center=True).mean()
            pipeline_data['rolling_std'] = pipeline_data['abs_volume'].rolling(window=14, center=True).std()
            pipeline_data['z_score'] = (pipeline_data['abs_volume'] - pipeline_data['rolling_mean']) / pipeline_data['rolling_std']
            
            anomalies = pipeline_data[abs(pipeline_data['z_score']) > 2.5]
            if len(anomalies) > 0:
                for _, anomaly in anomalies.iterrows():
                    pipeline_anomalies.append({
                        'pipeline_name': pipeline,
                        'date': anomaly['eff_gas_day'],
                        'volume': anomaly['abs_volume'],
                        'z_score': anomaly['z_score'],
                        'anomaly_type': 'Spike' if anomaly['z_score'] > 0 else 'Drop'
                    })
    
    pipeline_anomalies_df = pd.DataFrame(pipeline_anomalies)
    if len(pipeline_anomalies_df) > 0:
        pipeline_anomalies_df.to_csv(OUTPUT_DIR / "pipeline_anomalies.csv", index=False)
        pipeline_anomalies_df.to_excel(OUTPUT_DIR / "pipeline_anomalies.xlsx", index=False)
        
        print(f"   Detected {len(pipeline_anomalies_df)} pipeline-level anomalies")
        print(f"   Pipelines with anomalies: {pipeline_anomalies_df['pipeline_name'].nunique()}")
    else:
        print("   No significant pipeline-level anomalies detected")
    
    # 4. Machine Learning Anomaly Detection
    print("\n4️⃣ Machine Learning Anomaly Detection")
    
    try:
        # Prepare features for ML anomaly detection
        ml_features = df.groupby(['pipeline_name', 'eff_gas_day']).agg({
            'abs_volume': ['sum', 'mean', 'count'],
            'rec_del_sign': 'mean',
            'loc_name': 'nunique'
        }).reset_index()
        
        ml_features.columns = ['pipeline_name', 'eff_gas_day', 'total_volume', 'mean_volume', 'transaction_count', 'avg_flow_direction', 'unique_locations']
        
        # Add temporal features
        ml_features['day_of_week'] = ml_features['eff_gas_day'].dt.dayofweek
        ml_features['month'] = ml_features['eff_gas_day'].dt.month
        
        # Select numerical features
        feature_cols = ['total_volume', 'mean_volume', 'transaction_count', 'avg_flow_direction', 'unique_locations', 'day_of_week', 'month']
        X = ml_features[feature_cols].fillna(0)
        
        # Standardize features
        scaler = StandardScaler()
        X_scaled = scaler.fit_transform(X)
        
        # Apply Isolation Forest
        iso_forest = IsolationForest(contamination=0.05, random_state=42)
        ml_anomalies = iso_forest.fit_predict(X_scaled)
        
        # Add anomaly labels
        ml_features['ml_anomaly'] = ml_anomalies
        ml_anomalies_detected = ml_features[ml_features['ml_anomaly'] == -1]
        
        ml_anomalies_detected.to_csv(OUTPUT_DIR / "ml_detected_anomalies.csv", index=False)
        ml_anomalies_detected.to_excel(OUTPUT_DIR / "ml_detected_anomalies.xlsx", index=False)
        
        print(f"   ML detected {len(ml_anomalies_detected)} anomalous patterns")
        print(f"   Anomaly rate: {len(ml_anomalies_detected) / len(ml_features) * 100:.2f}%")
        
    except Exception as e:
        print(f"   ML anomaly detection failed: {e}")
    
    # 5. Create visualizations
    print("\n5️⃣ Creating Anomaly Visualizations")
    
    # Volume anomalies plot
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(15, 10))
    
    # Daily volume with anomalies
    ax1.plot(daily_volumes['eff_gas_day'], daily_volumes['abs_volume'], alpha=0.7, linewidth=1, label='Daily Volume')
    ax1.plot(daily_volumes['eff_gas_day'], daily_volumes['rolling_mean'], color='red', linewidth=2, label='30-Day Average')
    
    if len(volume_spikes) > 0:
        spikes = volume_spikes[volume_spikes['anomaly_type'] == 'Spike']
        drops = volume_spikes[volume_spikes['anomaly_type'] == 'Drop']
        
        if len(spikes) > 0:
            ax1.scatter(spikes['eff_gas_day'], spikes['abs_volume'], color='red', s=50, label='Volume Spikes', zorder=5)
        if len(drops) > 0:
            ax1.scatter(drops['eff_gas_day'], drops['abs_volume'], color='blue', s=50, label='Volume Drops', zorder=5)
    
    ax1.set_xlabel('Date')
    ax1.set_ylabel('Daily Volume')
    ax1.set_title('Daily Volume Trends with Anomaly Detection')
    ax1.legend()
    ax1.tick_params(axis='x', rotation=45)
    
    # Z-score plot
    ax2.plot(daily_volumes['eff_gas_day'], daily_volumes['z_score'], alpha=0.7, linewidth=1)
    ax2.axhline(y=3, color='red', linestyle='--', alpha=0.7, label='Anomaly Threshold (+/-3)')
    ax2.axhline(y=-3, color='red', linestyle='--', alpha=0.7)
    ax2.axhline(y=0, color='black', linestyle='-', alpha=0.3)
    ax2.set_xlabel('Date')
    ax2.set_ylabel('Z-Score')
    ax2.set_title('Volume Z-Score (30-Day Rolling)')
    ax2.legend()
    ax2.tick_params(axis='x', rotation=45)
    
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "volume_anomaly_detection.png", dpi=150, bbox_inches='tight')
    plt.close()
    
    # 6. Save comprehensive results
    print("\n6️⃣ Saving Results")
    
    # Compile results
    results = {
        'volume_anomalies': {
            'total_detected': len(volume_spikes),
            'spikes': len(volume_spikes[volume_spikes['anomaly_type'] == 'Spike']) if len(volume_spikes) > 0 else 0,
            'drops': len(volume_spikes[volume_spikes['anomaly_type'] == 'Drop']) if len(volume_spikes) > 0 else 0
        },
        'missing_data': {
            'columns_with_missing': len(missing_analysis[missing_analysis['missing_count'] > 0]),
            'highest_missing_column': missing_analysis.index[0],
            'highest_missing_percentage': missing_analysis.iloc[0]['missing_percentage']
        },
        'pipeline_anomalies': {
            'total_detected': len(pipeline_anomalies_df) if len(pipeline_anomalies_df) > 0 else 0,
            'affected_pipelines': pipeline_anomalies_df['pipeline_name'].nunique() if len(pipeline_anomalies_df) > 0 else 0
        }
    }
    
    # Save metadata
    with open(OUTPUT_DIR / "anomaly_detection_metadata.json", 'w') as f:
        json.dump(metadata, f, indent=2, default=str)
    
    # Save complete results
    with open(OUTPUT_DIR / "anomaly_detection_results.json", 'w') as f:
        json.dump(results, f, indent=2, default=str)
    
    # Create summary report
    summary_report = f"""# Phase 5.1: Anomaly Detection Analysis Summary

## Overview
- **Total Records**: {len(df):,}
- **Analysis Date**: {datetime.now().strftime('%Y-%m-%d %H:%M')}
- **Detection Methods**: Statistical Z-score, Rolling averages, Machine learning

## Key Findings

### Volume Anomalies
- **Total Detected**: {results['volume_anomalies']['total_detected']}
- **Volume Spikes**: {results['volume_anomalies']['spikes']}
- **Volume Drops**: {results['volume_anomalies']['drops']}
- **Detection Rate**: {results['volume_anomalies']['total_detected'] / len(daily_volumes) * 100:.2f}% of days

### Pipeline-Level Anomalies
- **Total Detected**: {results['pipeline_anomalies']['total_detected']}
- **Affected Pipelines**: {results['pipeline_anomalies']['affected_pipelines']}

### Data Quality Issues
- **Columns with Missing Data**: {results['missing_data']['columns_with_missing']}
- **Highest Missing**: {results['missing_data']['highest_missing_column']} ({results['missing_data']['highest_missing_percentage']:.1f}%)

## Business Implications

### Operational Disruptions
- **Frequency**: {'High' if results['volume_anomalies']['total_detected'] > 50 else 'Moderate' if results['volume_anomalies']['total_detected'] > 20 else 'Low'} anomaly frequency
- **Impact Assessment**: Volume spikes may indicate supply disruptions or demand surges
- **Monitoring Priority**: Focus on pipelines with recurring anomalies

### Data Quality
- **Completeness**: {'Good' if results['missing_data']['highest_missing_percentage'] < 20 else 'Fair' if results['missing_data']['highest_missing_percentage'] < 50 else 'Poor'} overall data quality
- **Reliability**: Missing data patterns may affect analysis accuracy

### Risk Management
- **Early Warning**: Anomaly detection enables proactive response
- **Capacity Planning**: Spike patterns inform infrastructure needs
- **Market Intelligence**: Unusual patterns may indicate market events

## Files Generated
- `volume_anomaly_detection.png` - Volume trends with anomaly markers
- `volume_anomalies.csv/xlsx` - Detected volume anomalies
- `pipeline_anomalies.csv/xlsx` - Pipeline-specific anomalies
- `ml_detected_anomalies.csv/xlsx` - Machine learning detected patterns
- `missing_data_analysis.csv/xlsx` - Missing data pattern analysis
- `anomaly_detection_metadata.json` - Analysis metadata
- `anomaly_detection_results.json` - Complete results data

## Next Steps
- Investigate root causes of major anomalies
- Develop automated anomaly monitoring system
- Correlate anomalies with external market events
- Implement real-time anomaly alerting
"""
    
    with open(OUTPUT_DIR / "anomaly_detection_summary.md", 'w') as f:
        f.write(summary_report)
    
    print(f"✅ Phase 5.1 Complete! Results saved to: {OUTPUT_DIR}")
    print(f"📊 Generated {len(list(OUTPUT_DIR.glob('*')))} output files")
    
    return results

def analyze_anomalies():
    return detect_anomalies()


if __name__ == "__main__":
    detect_anomalies()
