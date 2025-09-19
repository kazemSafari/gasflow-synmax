#!/usr/bin/env python3
"""
Optimized Entity Resolution Pipeline
Multi-stage workflow with multiprocessing for natural gas pipeline data
"""

import sys
import os
from pathlib import Path
import json
import time
from datetime import datetime
from src.shared.configs import load_json_config
from src.shared.qa_gates import evaluate_er_gates, write_md_report

# Add project root to Python path
current_dir = Path(__file__).parent.absolute()
project_root = current_dir.parent.parent  # Go up to project root
sys.path.insert(0, str(project_root))

# Import optimized entity resolver
try:
    from src.entity_recognition.core.optimized_entity_resolver import OptimizedEntityResolver
except ImportError as e:
    print(f"❌ Failed to import OptimizedEntityResolver: {e}")
    print(f"Current directory: {current_dir}")
    print(f"Project root: {project_root}")
    sys.exit(1)


def main():
    """Run the optimized entity resolution pipeline"""
    print("🧘‍♀️ Starting Optimized Entity Resolution Pipeline")
    print(f"Execution time: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
    
    # Configuration
    config_file = project_root / "config" / "entity_resolution.json"
    er_policy_file = project_root / "config" / "er_policy.json"
    qa_gates_file = project_root / "config" / "qa_gates.json"
    data_file = project_root / "data" / "pipeline_data.parquet"
    output_dir = project_root / "results" / "entity_recognition"
    
    # Validate inputs
    if not config_file.exists():
        print(f"❌ Configuration file not found: {config_file}")
        sys.exit(1)
    
    if not data_file.exists():
        print(f"❌ Data file not found: {data_file}")
        sys.exit(1)
    
    # Load configuration
    try:
        with open(config_file, 'r') as f:
            config = json.load(f)
        print(f"✅ Configuration loaded: {config_file}")
    except Exception as e:
        print(f"❌ Failed to load configuration: {e}")
        sys.exit(1)

    # Load optional policy and QA gates
    er_policy = None
    qa_gates = None
    try:
        er_policy = load_json_config(er_policy_file)
        print(f"✅ ER policy loaded: {er_policy_file}")
    except Exception:
        print(f"⚠️  ER policy not found or invalid: {er_policy_file}")
    try:
        qa_gates = load_json_config(qa_gates_file)
        print(f"✅ QA gates loaded: {qa_gates_file}")
    except Exception:
        print(f"⚠️  QA gates not found or invalid: {qa_gates_file}")
    
    # Create output directory
    output_dir.mkdir(exist_ok=True)
    
    # Initialize resolver
    try:
        resolver = OptimizedEntityResolver(str(config_file))
        print(f"✅ OptimizedEntityResolver initialized")
    except Exception as e:
        print(f"❌ Failed to initialize resolver: {e}")
        sys.exit(1)
    
    # Run complete workflow
    pipeline_start = time.time()
    
    try:
        print(f"\n🚀 Launching optimized entity resolution workflow...")
        print(f"Input: {data_file}")
        print(f"Output: {output_dir}")
        print(f"Configuration: {config_file}")
        print("-" * 60)
        
        # Execute workflow
        results = resolver.run_complete_workflow(str(data_file), str(output_dir))
        
        pipeline_time = time.time() - pipeline_start
        
        # Display results
        print("\n" + "=" * 60)
        print("📊 PIPELINE EXECUTION SUMMARY")
        print("=" * 60)
        
        if results['success']:
            print(f"✅ Status: SUCCESS")
            print(f"⏱️  Total Time: {pipeline_time:.1f} seconds")
            print(f"📈 Overall Reduction: {results['overall_reduction_percentage']:.1f}%")
            print(f"📁 Generated Files: {len(results['generated_files'])}")
            
            # Column-wise results
            stats = results['results']['statistics']
            print(f"\n📋 Column-wise Results:")
            for column, stat in stats.items():
                original = stat['original_unique_count']
                canonical = stat['canonical_count']
                reduction = stat['reduction_percentage']
                print(f"   {column:20}: {original:,} → {canonical:,} entities ({reduction:.1f}% reduction)")
            
            # Generated files
            print(f"\n📄 Generated Files:")
            for file_path in results['generated_files']:
                file_name = Path(file_path).name
                print(f"   ✓ {file_name}")
            
            # Evaluate QA gates if available
            if qa_gates:
                passed, report_md = evaluate_er_gates(results['results'], qa_gates)
                qa_report_path = output_dir / "qa_stage3.md"
                write_md_report(qa_report_path, report_md)
                gate_status = "PASS" if passed else "WARN"
                print(f"\n🧪 QA Stage 3: {gate_status} — report: {qa_report_path}")

            # Surface ER policy summary (non-enforcing)
            if er_policy:
                thresholds = er_policy.get("thresholds", {})
                outputs = er_policy.get("outputs", {}).get("columns", {})
                print("\n📜 ER policy (summary):")
                print(f"   thresholds: {thresholds}")
                print(f"   output columns: {outputs}")

            print(f"\n🎉 Entity resolution completed successfully!")
            print(f"Results saved to: {output_dir}")
            
        else:
            print(f"❌ Status: FAILED")
            print(f"⏱️  Execution Time: {results['execution_time']:.1f} seconds")
            print(f"💥 Error: {results['error']}")
            
            # Show execution log for debugging
            if 'execution_log' in results:
                print(f"\n📜 Execution Log:")
                for log_entry in results['execution_log'][-10:]:  # Last 10 entries
                    timestamp = log_entry.get('timestamp', '')
                    step = log_entry.get('step', '')
                    details = log_entry.get('details', '')
                    print(f"   [{timestamp}] {step}: {details}")
            
            print(f"\n💡 Check the logs above for debugging information.")
            sys.exit(1)
    
    except KeyboardInterrupt:
        print(f"\n⚠️  Pipeline interrupted by user after {time.time() - pipeline_start:.1f}s")
        print(f"Partial results may be available in: {output_dir}")
        sys.exit(1)
    except Exception as e:
        pipeline_time = time.time() - pipeline_start
        print(f"\n💥 Unexpected error after {pipeline_time:.1f}s: {str(e)}")
        import traceback
        print(f"\nTraceback:")
        traceback.print_exc()
        sys.exit(1)


def test_imports():
    """Test that all required components can be imported"""
    print("🧪 Testing component imports...")
    
    try:
        from optimized_entity_resolver import OptimizedEntityResolver
        print("   ✅ OptimizedEntityResolver")
    except ImportError as e:
        print(f"   ❌ OptimizedEntityResolver: {e}")
        return False
    
    try:
        from multiprocess_fuzzy_matcher import MultiprocessFuzzyMatcher
        print("   ✅ MultiprocessFuzzyMatcher")
    except ImportError as e:
        print(f"   ❌ MultiprocessFuzzyMatcher: {e}")
        return False
    
    try:
        from semantic_matcher_spacy import SemanticMatcherSpacy
        print("   ✅ SemanticMatcherSpacy")
    except ImportError as e:
        print(f"   ❌ SemanticMatcherSpacy: {e}")
        return False
    
    try:
        from cross_column_matcher import CrossColumnMatcher
        print("   ✅ CrossColumnMatcher")
    except ImportError as e:
        print(f"   ❌ CrossColumnMatcher: {e}")
        return False
    
    print("   🎉 All imports successful!")
    return True


def validate_environment():
    """Validate that the environment has required packages"""
    print("🔍 Validating environment...")
    
    required_packages = [
        'pandas', 'numpy', 'rapidfuzz', 'pathlib'
    ]
    
    optional_packages = [
        'spacy'  # Optional for semantic matching
    ]
    
    for package in required_packages:
        try:
            __import__(package)
            print(f"   ✅ {package}")
        except ImportError:
            print(f"   ❌ {package} (REQUIRED)")
            return False
    
    for package in optional_packages:
        try:
            __import__(package)
            print(f"   ✅ {package} (optional)")
        except ImportError:
            print(f"   ⚠️  {package} (optional - semantic matching will use regex only)")
    
    print("   🎉 Environment validation completed!")
    return True


def show_usage():
    """Show usage information"""
    print("""
🧘‍♀️ Optimized Entity Resolution Pipeline

USAGE:
    python run_entity_resolution.py [OPTIONS]

OPTIONS:
    --test-imports    Test component imports only
    --validate-env    Validate environment only
    --help           Show this help message

DESCRIPTION:
    This script runs the optimized entity resolution pipeline with multiprocessing
    for natural gas pipeline data. It processes pipeline_name, loc_name, 
    connecting_pipeline, and connecting_entity columns to create canonical
    entity mappings.

WORKFLOW:
    Phase 1: Individual column canonicalization (unique values → canonical entities)
    Phase 2: Cross-column matching (pipeline_name ↔ connecting_pipeline ↔ connecting_entity)
    
OUTPUT:
    - Individual column canonical mappings (CSV)
    - Unified entity lookup table (CSV) 
    - Detailed analysis results (JSON)
    - Summary report (Markdown)

REQUIREMENTS:
    - Python 3.8+
    - pandas, numpy, rapidfuzz
    - Optional: spacy (for enhanced semantic matching)

CONFIGURATION:
    Edit config/config.json to modify matching thresholds, performance settings,
    and output options.
""")


if __name__ == "__main__":
    if len(sys.argv) > 1:
        if "--test-imports" in sys.argv:
            success = test_imports()
            sys.exit(0 if success else 1)
        elif "--validate-env" in sys.argv:
            success = validate_environment()
            sys.exit(0 if success else 1)
        elif "--help" in sys.argv:
            show_usage()
            sys.exit(0)
        else:
            print(f"Unknown option: {sys.argv[1]}")
            print("Use --help for usage information")
            sys.exit(1)
    else:
        # Validate environment first
        if not validate_environment():
            print("\n❌ Environment validation failed. Please install required packages.")
            sys.exit(1)
        
        # Test imports
        if not test_imports():
            print("\n❌ Import test failed. Check component files.")
            sys.exit(1)
        
        # Run main pipeline
        main()