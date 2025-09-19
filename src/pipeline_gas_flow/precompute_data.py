#!/usr/bin/env python3
"""
Gas Flow Dashboard Data Preprocessing

Precomputes heavy computational operations for the gas flow dashboard
and saves results to KEEP/gas_flow/ for fast loading.

This script addresses performance bottlenecks by:
1. Loading 302MB canonical dataset once
2. Performing all heavy groupby operations
3. Saving lightweight precomputed results
4. Enabling dashboard to load cached data instead of real-time computation

Usage:
    python src/pipeline_gas_flow/precompute_data.py
"""

import pandas as pd
import numpy as np
import json
from pathlib import Path
from typing import Dict, Any
import time

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

from utils.paths import get_repo_root, keep_dir, get_canonical_data_file


def load_and_clean_data():
    """Load and clean the canonical dataset once."""
    print("📁 Loading canonical dataset (302MB)...")
    start_time = time.time()
    
    df = pd.read_parquet(get_canonical_data_file())
    
    # Clean data - work with views, no copies
    excluded_cols = ['latitude', 'longitude', 'country_name']
    available_cols = [col for col in df.columns if col not in excluded_cols]
    df = df[available_cols]  # View, not copy
    df = df.dropna(subset=['scheduled_quantity'])
    df['abs_volume'] = df['scheduled_quantity'].abs()
    df['flow_direction'] = df['rec_del_sign'].map({1: 'Receipt', -1: 'Delivery'})
    
    load_time = time.time() - start_time
    print(f"✅ Dataset loaded and cleaned in {load_time:.2f}s")
    print(f"   Records: {len(df):,}")
    print(f"   Memory usage: {df.memory_usage(deep=True).sum() / 1024**2:.1f} MB")
    
    return df


def precompute_category_analysis(df: pd.DataFrame) -> Dict[str, Any]:
    """Precompute category net flow analysis."""
    print("🔄 Computing category analysis...")
    start_time = time.time()
    
    # Calculate net flow by category (Receipt - Delivery)
    category_netflow = df.groupby('category_short').agg({
        'rec_del_sign': 'sum',  # This gives net flow (receipts - deliveries)
        'abs_volume': 'count'   # Transaction count for reference
    }).round(0)
    
    category_netflow.columns = ['net_flow', 'transaction_count']
    category_netflow = category_netflow.sort_values('net_flow', ascending=True)
    
    result = {
        'category_netflow': category_netflow.to_dict('index'),
        'computation_time': time.time() - start_time
    }
    
    print(f"✅ Category analysis completed in {result['computation_time']:.3f}s")
    return result


def precompute_state_analysis(df: pd.DataFrame) -> Dict[str, Any]:
    """Precompute comprehensive state-level analysis."""
    print("🔄 Computing state analysis...")
    start_time = time.time()
    
    # State-level analysis for geographic charts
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
    
    # Regional mapping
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
    
    # Flow balance distribution
    flow_counts = state_analysis['flow_type'].value_counts()
    
    result = {
        'state_analysis': state_analysis.to_dict('index'),
        'flow_balance_distribution': flow_counts.to_dict(),
        'computation_time': time.time() - start_time
    }
    
    print(f"✅ State analysis completed in {result['computation_time']:.3f}s")
    return result


def precompute_detailed_state_stats(df: pd.DataFrame) -> Dict[str, Any]:
    """Precompute detailed state statistics for flow maps."""
    print("🔄 Computing detailed state statistics...")
    start_time = time.time()
    
    # Detailed state statistics
    state_stats = df.groupby('state_abb').agg({
        'abs_volume': ['sum', 'count'],
        'rec_del_sign': lambda x: (x == 1).sum(),
        'scheduled_quantity': 'count',
        'pipeline_name': 'nunique',
        'loc_name': 'nunique'
    })
    
    state_stats.columns = ['total_volume', 'transaction_count', 'receipts', 'total_transactions', 'unique_pipelines', 'unique_locations']
    state_stats['deliveries'] = state_stats['total_transactions'] - state_stats['receipts']
    state_stats['receipt_ratio'] = (state_stats['receipts'] / state_stats['total_transactions'] * 100).fillna(0)
    state_stats['net_flow'] = state_stats['receipts'] - state_stats['deliveries']
    state_stats['total_volume_billions'] = state_stats['total_volume'] / 1e9
    
    # Consistent flow type classification
    def classify_flow_type_consistent(net_flow, receipt_ratio):
        if net_flow > 100000:
            return 'Major Producer'
        elif net_flow > 10000:
            return 'Balanced/Minor Producer'
        elif net_flow > -10000:
            return 'Balanced'
        else:
            return 'Major Consumer'
    
    state_stats['flow_type_consistent'] = state_stats.apply(
        lambda x: classify_flow_type_consistent(x['net_flow'], x['receipt_ratio']), axis=1
    )
    
    # Add state names
    state_names = {
        'AL': 'Alabama', 'AZ': 'Arizona', 'AR': 'Arkansas', 'CA': 'California',
        'CO': 'Colorado', 'CT': 'Connecticut', 'DE': 'Delaware', 'FL': 'Florida',
        'GA': 'Georgia', 'ID': 'Idaho', 'IL': 'Illinois', 'IN': 'Indiana',
        'IA': 'Iowa', 'KS': 'Kansas', 'KY': 'Kentucky', 'LA': 'Louisiana',
        'ME': 'Maine', 'MD': 'Maryland', 'MA': 'Massachusetts', 'MI': 'Michigan',
        'MN': 'Minnesota', 'MS': 'Mississippi', 'MO': 'Missouri', 'MT': 'Montana',
        'NE': 'Nebraska', 'NV': 'Nevada', 'NH': 'New Hampshire', 'NJ': 'New Jersey',
        'NM': 'New Mexico', 'NY': 'New York', 'NC': 'North Carolina', 'ND': 'North Dakota',
        'OH': 'Ohio', 'OK': 'Oklahoma', 'OR': 'Oregon', 'PA': 'Pennsylvania',
        'RI': 'Rhode Island', 'SC': 'South Carolina', 'SD': 'South Dakota', 'TN': 'Tennessee',
        'TX': 'Texas', 'UT': 'Utah', 'VT': 'Vermont', 'VA': 'Virginia',
        'WA': 'Washington', 'WV': 'West Virginia', 'WI': 'Wisconsin', 'WY': 'Wyoming'
    }
    
    state_stats['state_name'] = state_stats.index.map(state_names)
    
    result = {
        'state_stats': state_stats.to_dict('index'),
        'computation_time': time.time() - start_time
    }
    
    print(f"✅ Detailed state statistics completed in {result['computation_time']:.3f}s")
    return result


def precompute_regional_data(df: pd.DataFrame) -> Dict[str, Any]:
    """Precompute regional analysis data."""
    print("🔄 Computing regional analysis...")
    start_time = time.time()
    
    # Load region mapping
    region_map_path = get_repo_root() / "config" / "region_mapping.json"
    if region_map_path.exists():
        with open(region_map_path, 'r') as f:
            map_json = json.load(f)
        state_to_region = {abbr.upper(): v.get('region') for abbr, v in map_json.items()}
    else:
        # Fallback mapping
        state_to_region = {}
    
    # Regional aggregation - work with view
    regional_cols = ['state_abb', 'scheduled_quantity']
    regional_view = df[regional_cols]  # View, not copy
    
    # Create minimal working dataframe only for state processing
    regional_slim = regional_view.assign(
        state_abb=regional_view['state_abb'].astype(str).str.upper().str.strip()
    )
    
    regional_state_stats = (
        regional_slim.groupby('state_abb', as_index=False)
            .agg(total_records=('state_abb', 'size'), total_volume=('scheduled_quantity', 'sum'))
    )
    
    regional_state_stats['region'] = regional_state_stats['state_abb'].map(state_to_region).fillna('Unknown')
    regional_state_stats = regional_state_stats[regional_state_stats['region'] != 'Unknown'].copy()
    
    result = {
        'regional_state_stats': regional_state_stats.to_dict('records'),
        'computation_time': time.time() - start_time
    }
    
    print(f"✅ Regional analysis completed in {result['computation_time']:.3f}s")
    return result


def save_precomputed_data(data: Dict[str, Any], output_dir: Path):
    """Save all precomputed data to files."""
    print("💾 Saving precomputed data...")
    
    # Save each component as separate files for selective loading
    components = [
        ('category_analysis.json', data['category_analysis']),
        ('state_analysis.json', data['state_analysis']),
        ('detailed_state_stats.json', data['detailed_state_stats']),
        ('regional_data.json', data['regional_data'])
    ]
    
    total_size = 0
    for filename, component_data in components:
        filepath = output_dir / filename
        with open(filepath, 'w') as f:
            json.dump(component_data, f, indent=2)
        
        file_size = filepath.stat().st_size
        total_size += file_size
        print(f"  ✅ {filename}: {file_size / 1024:.1f} KB")
    
    # Save metadata
    metadata = {
        'created_at': pd.Timestamp.now().isoformat(),
        'total_computation_time': sum([
            data['category_analysis']['computation_time'],
            data['state_analysis']['computation_time'],
            data['detailed_state_stats']['computation_time'],
            data['regional_data']['computation_time']
        ]),
        'total_cache_size_kb': total_size / 1024,
        'components': [comp[0] for comp in components]
    }
    
    metadata_path = output_dir / 'metadata.json'
    with open(metadata_path, 'w') as f:
        json.dump(metadata, f, indent=2)
    
    print(f"📊 Total cache size: {total_size / 1024:.1f} KB")
    print(f"📊 Total computation time: {metadata['total_computation_time']:.2f}s")
    print(f"✅ Metadata saved to {metadata_path}")


def main():
    """Main preprocessing pipeline."""
    print("🧘‍♀️ Gas Flow Dashboard Data Preprocessing")
    print("=" * 60)
    
    overall_start = time.time()
    output_dir = keep_dir() / "gas_flow"
    output_dir.mkdir(exist_ok=True)
    
    # Load and clean data once
    df = load_and_clean_data()
    
    # Precompute all heavy operations
    precomputed_data = {
        'category_analysis': precompute_category_analysis(df),
        'state_analysis': precompute_state_analysis(df),
        'detailed_state_stats': precompute_detailed_state_stats(df),
        'regional_data': precompute_regional_data(df)
    }
    
    # Save all precomputed data
    save_precomputed_data(precomputed_data, output_dir)
    
    total_time = time.time() - overall_start
    print("=" * 60)
    print(f"🎉 Preprocessing completed successfully!")
    print(f"⏱️  Total time: {total_time:.2f}s")
    print(f"📁 Cache location: {output_dir}")
    print(f"🚀 Dashboard startup should now be significantly faster!")


if __name__ == "__main__":
    main()
