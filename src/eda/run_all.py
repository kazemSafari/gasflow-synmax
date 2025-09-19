from __future__ import annotations

def main() -> None:
    # Lazy imports to reduce startup overhead
    from .eda_temporal_analysis import analyze_temporal_foundation
    from .eda_phase2_1 import analyze_infrastructure_mapping
    from .eda_phase2_2 import analyze_geographic_distribution
    from .eda_phase2_3 import analyze_transaction_flow
    # from .eda_phase2_4_gas_flow_map import analyze_gas_flow_patterns
    from .eda_phase3_1 import analyze_volume_patterns
    from .eda_phase3_2 import analyze_temporal_patterns
    from .eda_phase4_1 import analyze_cross_variable_relationships
    from .eda_phase4_2 import analyze_network_topology
    from .eda_phase5_1 import analyze_anomalies
    from .eda_phase5_2 import analyze_market_structure
    from .eda_phase6_1 import create_geographic_visualizations
    from .eda_phase6_2 import create_temporal_visualizations

    print("🧘‍♀️ Running EDA suite…")

    # analyze_temporal_foundation()  # ✅ COMPLETED
    # analyze_infrastructure_mapping()  # ✅ COMPLETED  
    # analyze_geographic_distribution()  # ✅ COMPLETED
    # analyze_transaction_flow()  # ✅ COMPLETED
    # analyze_gas_flow_patterns()
    
    analyze_volume_patterns()
    analyze_temporal_patterns()
    analyze_cross_variable_relationships()
    analyze_network_topology()
    analyze_anomalies()
    analyze_market_structure()
    create_geographic_visualizations()
    create_temporal_visualizations()


if __name__ == "__main__":
    main()


