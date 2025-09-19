#!/usr/bin/env python3
"""
Optimized Entity Resolution System
Multi-stage workflow with multiprocessing for natural gas pipeline data
"""

import pandas as pd
import numpy as np
from typing import Dict, List, Set, Tuple, Optional, Any
from collections import defaultdict, Counter
import json
import time
from pathlib import Path
from datetime import datetime
import multiprocessing as mp
from concurrent.futures import ProcessPoolExecutor, as_completed
import warnings
warnings.filterwarnings('ignore')

from ..matchers.multiprocess_fuzzy_matcher import MultiprocessFuzzyMatcher
from ..matchers.semantic_matcher_spacy import SemanticMatcherSpacy
from ..matchers.cross_column_matcher import CrossColumnMatcher


class OptimizedEntityResolver:
    """Optimized entity resolution using unique values and multiprocessing"""
    
    def __init__(self, config_path: str):
        # Load configuration
        with open(config_path, 'r') as f:
            self.config = json.load(f)
        
        # Target columns
        self.target_columns = ['pipeline_name', 'loc_name', 'connecting_pipeline', 'connecting_entity']
        
        # Initialize components
        self.fuzzy_matcher = MultiprocessFuzzyMatcher(self.config)
        self.semantic_matcher = SemanticMatcherSpacy(self.config)
        self.cross_column_matcher = CrossColumnMatcher(self.config)
        
        # Data and results storage
        self.data = None
        self.column_uniques = {}
        self.column_canonical_mappings = {}
        self.cross_column_canonical_mappings = {}
        
        # Execution tracking
        self.execution_log = []
        self.timing_stats = {}
        
    def load_data(self, file_path: str) -> None:
        """Load pipeline data"""
        start_time = time.time()
        self._log_step("Loading data", f"Reading from {file_path}")
        
        self.data = pd.read_parquet(file_path)
        
        load_time = time.time() - start_time
        self.timing_stats['data_loading'] = load_time
        self._log_step("Data loaded", f"Loaded {len(self.data):,} records in {load_time:.1f}s")
    
    def extract_column_uniques(self) -> Dict[str, List[str]]:
        """Extract unique values from each target column"""
        start_time = time.time()
        self._log_step("Extracting unique values", "Processing all target columns")
        
        self.column_uniques = {}
        
        for column in self.target_columns:
            if column in self.data.columns:
                # Get unique non-null values
                unique_values = self.data[column].dropna().unique().tolist()
                self.column_uniques[column] = unique_values
                
                self._log_step(f"Unique extraction: {column}", 
                              f"{len(unique_values):,} unique values from {len(self.data):,} records")
            else:
                self._log_step(f"Column missing: {column}", "Skipping missing column")
        
        extraction_time = time.time() - start_time
        self.timing_stats['unique_extraction'] = extraction_time
        
        total_uniques = sum(len(values) for values in self.column_uniques.values())
        self._log_step("Unique extraction completed", 
                      f"Total {total_uniques:,} unique values in {extraction_time:.1f}s")
        
        return self.column_uniques

    # --- Helpers for exact-match canonicalization ---
    @staticmethod
    def _normalize_base_name(name: str) -> str:
        """Normalize an entity name to a base form for exact grouping.
        - Casefold, strip, collapse spaces
        - Remove common legal suffixes and punctuation
        """
        if not isinstance(name, str):
            name = str(name)
        s = name.strip()
        # Remove punctuation that often varies
        for ch in [',', '.', ';', ':', '(', ')', '/', '\\']:
            s = s.replace(ch, ' ')
        s = ' '.join(s.split())
        s_cf = s.casefold()
        # Remove legal/entity suffixes (simple heuristic)
        tokens = s_cf.split()
        stop = {
            'llc', 'l.l.c', 'inc', 'inc.', 'co', 'co.', 'company', 'ltd', 'l.p.', 'lp', 'l.p', 'corp', 'corporation',
            'pipeline', 'gas', 'energy', 'transmission', 'storage'
        }
        tokens = [t for t in tokens if t not in stop]
        return ' '.join(tokens)

    def _canonical_from_variants(self, variants: List[str]) -> str:
        """Choose a display canonical from original variants using simple scoring."""
        def score(entity: str) -> float:
            score_val = 0.0
            # Prefer proper case over all lower/upper
            if entity.istitle():
                score_val += 10
            elif entity.isupper():
                score_val -= 5
            elif entity.islower():
                score_val -= 2
            # Prefer longer descriptive names
            score_val += min(len(entity), 80) * 0.1
            # Prefer containing business terms for readability
            for term in ['Pipeline', 'Gas', 'Energy', 'Company', 'Inc', 'LLC', 'Corporation']:
                if term in entity:
                    score_val += 3
                    break
            return score_val
        try:
            return max(variants, key=score)
        except Exception:
            return variants[0]
    
    def canonicalize_individual_columns(self) -> Dict[str, Dict[str, str]]:
        """Phase 1: Canonicalize each column individually using unique values"""
        self._log_step("Starting Phase 1", "Individual column canonicalization")
        
        self.column_canonical_mappings = {}
        
        for column, unique_values in self.column_uniques.items():
            self._log_step(f"Processing column: {column}", f"{len(unique_values):,} unique values")
            
            start_time = time.time()

            # Step 0: Exact-match grouping by normalized base name
            base_to_variants: Dict[str, List[str]] = defaultdict(list)
            for v in unique_values:
                base_to_variants[self._normalize_base_name(v)].append(v)

            exact_mapping: Dict[str, str] = {}
            exact_canonicals: Dict[str, List[str]] = {}
            for base, variants in base_to_variants.items():
                if len(variants) > 1 and base:
                    canonical_name = self._canonical_from_variants(variants)
                    exact_canonicals[canonical_name] = variants
                    for var in variants:
                        exact_mapping[var] = canonical_name

            # Step 1: Conservative fuzzy matching on remaining unmatched values
            remaining_values = [v for v in unique_values if v not in exact_mapping]
            fuzzy_mapping = self.fuzzy_matcher.fuzzy_match_unique_values(remaining_values, column)
            fuzzy_time = time.time() - start_time

            already_matched = set(exact_mapping.keys())
            for canonical, variants in fuzzy_mapping.items():
                for v in variants:
                    if v not in already_matched:
                        exact_mapping[v] = canonical
                exact_canonicals.setdefault(canonical, []).extend([v for v in variants if v not in exact_canonicals.get(canonical, [])])

            # Step 2: Semantic matching on remaining
            unmatched_values = [v for v in unique_values if v not in exact_mapping]

            semantic_start = time.time()
            semantic_mapping = self.semantic_matcher.semantic_match_unique_values(
                unmatched_values, column
            )
            semantic_time = time.time() - semantic_start

            # Combine all
            combined_mapping = self._combine_fuzzy_semantic_results(
                fuzzy_mapping, semantic_mapping, remaining_values
            )
            # Merge with exact mappings (exact wins)
            final_mapping: Dict[str, str] = {}
            # exact groups: assign canonical
            for canonical, variants in exact_canonicals.items():
                for v in variants:
                    final_mapping[v] = canonical
            # add remaining from combined mapping (combined_mapping is Dict[str, str])
            for original, canonical in combined_mapping.items():
                final_mapping.setdefault(original, canonical)

            # Ensure singletons map to themselves
            for v in unique_values:
                final_mapping.setdefault(v, v)

            self.column_canonical_mappings[column] = final_mapping
            
            total_time = time.time() - start_time
            self.timing_stats[f'{column}_canonicalization'] = total_time
            
            # Log results
            original_count = len(unique_values)
            canonical_count = len(set(combined_mapping.values()))
            reduction = (1 - canonical_count / original_count) * 100 if original_count > 0 else 0
            
            self._log_step(f"Column {column} completed", 
                          f"{original_count:,} → {canonical_count:,} canonical ({reduction:.1f}% reduction) "
                          f"in {total_time:.1f}s (fuzzy: {fuzzy_time:.1f}s, semantic: {semantic_time:.1f}s)")
        
        return self.column_canonical_mappings
    
    def cross_column_matching(self) -> Dict[str, Dict[str, str]]:
        """Phase 2: Cross-column entity matching"""
        self._log_step("Starting Phase 2", "Cross-column entity matching")
        
        # loc_name remains standalone (independent locations)
        if 'loc_name' in self.column_canonical_mappings:
            self.cross_column_canonical_mappings['loc_name'] = self.column_canonical_mappings['loc_name']
            self._log_step("loc_name canonicals", "Keeping location canonicals independent")
        
        # Step 1: Match pipeline_name <-> connecting_pipeline
        if 'pipeline_name' in self.column_canonical_mappings and 'connecting_pipeline' in self.column_canonical_mappings:
            start_time = time.time()
            
            pipeline_canonicals = set(self.column_canonical_mappings['pipeline_name'].values())
            connecting_canonicals = set(self.column_canonical_mappings['connecting_pipeline'].values())
            
            self._log_step("Cross-matching pipelines", 
                          f"Matching {len(pipeline_canonicals):,} pipeline_name vs {len(connecting_canonicals):,} connecting_pipeline canonicals")
            
            # Cross-match the canonical sets
            pipeline_cross_mapping = self.cross_column_matcher.cross_match_canonicals(
                list(pipeline_canonicals), 
                list(connecting_canonicals),
                'pipeline_name', 'connecting_pipeline'
            )
            
            # Create unified pipeline canonical mapping
            unified_pipeline_mapping = self._create_unified_mapping(
                self.column_canonical_mappings['pipeline_name'],
                self.column_canonical_mappings['connecting_pipeline'],
                pipeline_cross_mapping
            )
            
            cross_time = time.time() - start_time
            self.timing_stats['pipeline_cross_matching'] = cross_time
            
            unified_count = len(set(unified_pipeline_mapping.values()))
            self._log_step("Pipeline cross-matching completed", 
                          f"Created {unified_count:,} unified pipeline canonicals in {cross_time:.1f}s")
        
        else:
            unified_pipeline_mapping = {}
            self._log_step("Pipeline cross-matching skipped", "Missing pipeline columns")
        
        # Step 2: Keep connecting_entity independent (avoid cross-role unification)
        for col in ['pipeline_name', 'connecting_pipeline']:
            if col in self.column_canonical_mappings:
                self.cross_column_canonical_mappings[col] = unified_pipeline_mapping
        if 'connecting_entity' in self.column_canonical_mappings:
            self.cross_column_canonical_mappings['connecting_entity'] = self.column_canonical_mappings['connecting_entity']
        
        return self.cross_column_canonical_mappings
    
    def generate_final_mappings(self) -> Dict[str, Any]:
        """Generate final canonical mappings and statistics"""
        self._log_step("Generating final mappings", "Creating lookup tables and statistics")
        
        final_results = {
            'column_mappings': self.cross_column_canonical_mappings,
            'statistics': {},
            'timing_stats': self.timing_stats,
            'execution_log': self.execution_log,
            'analysis_timestamp': datetime.now().isoformat()
        }
        
        # Calculate statistics for each column
        for column in self.target_columns:
            if column in self.column_uniques and column in self.cross_column_canonical_mappings:
                original_count = len(self.column_uniques[column])
                canonical_count = len(set(self.cross_column_canonical_mappings[column].values()))
                reduction_ratio = (1 - canonical_count / original_count) if original_count > 0 else 0
                
                final_results['statistics'][column] = {
                    'original_unique_count': original_count,
                    'canonical_count': canonical_count,
                    'reduction_ratio': reduction_ratio,
                    'reduction_percentage': reduction_ratio * 100
                }
        
        return final_results
    
    def save_results(self, output_dir: str, final_results: Dict[str, Any]) -> List[str]:
        """Save all results to files"""
        output_path = Path(output_dir)
        output_path.mkdir(exist_ok=True)
        
        generated_files = []
        
        # Save main results JSON
        results_file = output_path / "optimized_resolution_results.json"
        with open(results_file, 'w') as f:
            json.dump(final_results, f, indent=2, default=str)
        generated_files.append(str(results_file))
        
        # Save individual column mappings as CSV
        for column, mapping in final_results['column_mappings'].items():
            csv_file = output_path / f"{column}_canonical_mapping.csv"
            
            mapping_df = pd.DataFrame([
                {'original_entity': orig, 'canonical_entity': canon}
                for orig, canon in mapping.items()
            ])
            mapping_df.to_csv(csv_file, index=False)
            generated_files.append(str(csv_file))
        
        # Save unified lookup table combining all mappings
        lookup_file = output_path / "unified_entity_lookup.csv"
        
        lookup_data = []
        for column, mapping in final_results['column_mappings'].items():
            for original, canonical in mapping.items():
                lookup_data.append({
                    'column': column,
                    'original_entity': original,
                    'canonical_entity': canonical
                })
        
        lookup_df = pd.DataFrame(lookup_data)
        lookup_df.to_csv(lookup_file, index=False)
        generated_files.append(str(lookup_file))
        
        # Save summary report
        summary_file = output_path / "resolution_summary_report.md"
        self._generate_summary_report(final_results, summary_file)
        generated_files.append(str(summary_file))
        
        return generated_files
    
    def run_complete_workflow(self, input_file: str, output_dir: str) -> Dict[str, Any]:
        """Run the complete optimized entity resolution workflow"""
        workflow_start = time.time()
        
        try:
            self._log_step("Starting optimized workflow", "Multi-stage entity resolution with multiprocessing")
            
            # Load data
            self.load_data(input_file)
            
            # Extract unique values
            self.extract_column_uniques()
            
            # Phase 1: Individual column canonicalization
            self.canonicalize_individual_columns()
            
            # Phase 2: Cross-column matching
            self.cross_column_matching()
            
            # Generate final results
            final_results = self.generate_final_mappings()
            
            # Save results
            generated_files = self.save_results(output_dir, final_results)
            
            # Calculate total time
            total_time = time.time() - workflow_start
            self.timing_stats['total_workflow_time'] = total_time
            
            # Final summary
            total_original = sum(r['original_unique_count'] for r in final_results['statistics'].values())
            total_canonical = sum(r['canonical_count'] for r in final_results['statistics'].values())
            overall_reduction = (1 - total_canonical / total_original) * 100 if total_original > 0 else 0
            
            self._log_step("Workflow completed successfully", 
                          f"Processed {total_original:,} → {total_canonical:,} entities "
                          f"({overall_reduction:.1f}% reduction) in {total_time:.1f}s")
            
            return {
                'success': True,
                'results': final_results,
                'generated_files': generated_files,
                'total_time': total_time,
                'overall_reduction_percentage': overall_reduction
            }
            
        except Exception as e:
            error_time = time.time() - workflow_start
            self._log_step("Workflow failed", f"Error: {str(e)} after {error_time:.1f}s")
            
            return {
                'success': False,
                'error': str(e),
                'execution_time': error_time,
                'execution_log': self.execution_log
            }
    
    def _combine_fuzzy_semantic_results(self, fuzzy_mapping: Dict[str, List[str]], 
                                       semantic_mapping: Dict[str, List[str]], 
                                       all_values: List[str]) -> Dict[str, str]:
        """Combine fuzzy and semantic matching results into final mapping"""
        final_mapping = {}
        
        # Add fuzzy matches
        for canonical, variants in fuzzy_mapping.items():
            for variant in variants:
                final_mapping[variant] = canonical
        
        # Add semantic matches
        for canonical, variants in semantic_mapping.items():
            for variant in variants:
                final_mapping[variant] = canonical
        
        # Add unmatched values as their own canonicals
        for value in all_values:
            if value not in final_mapping:
                final_mapping[value] = value
        
        return final_mapping
    
    def _create_unified_mapping(self, mapping1: Dict[str, str], mapping2: Dict[str, str], 
                               cross_mapping: Dict[str, str]) -> Dict[str, str]:
        """Create unified mapping from two column mappings and their cross-mapping"""
        unified = {}
        
        # Process first mapping
        for original, canonical1 in mapping1.items():
            # Check if canonical1 has a cross-match
            final_canonical = cross_mapping.get(canonical1, canonical1)
            unified[original] = final_canonical
        
        # Process second mapping
        for original, canonical2 in mapping2.items():
            # Check if canonical2 has a cross-match (reverse lookup)
            final_canonical = canonical2
            for c1, c2 in cross_mapping.items():
                if c2 == canonical2:
                    final_canonical = c1
                    break
            unified[original] = final_canonical
        
        return unified
    
    def _create_final_unified_mapping(self, pipeline_mapping: Dict[str, str], 
                                     entity_mapping: Dict[str, str],
                                     cross_mapping: Dict[str, str]) -> Dict[str, str]:
        """Create final unified mapping including entity cross-matching"""
        final_unified = {}
        
        # Process pipeline mapping
        for original, pipeline_canonical in pipeline_mapping.items():
            final_canonical = cross_mapping.get(pipeline_canonical, pipeline_canonical)
            final_unified[original] = final_canonical
        
        # Process entity mapping
        for original, entity_canonical in entity_mapping.items():
            # Check if entity_canonical has a reverse cross-match
            final_canonical = entity_canonical
            for pipeline_canon, entity_canon in cross_mapping.items():
                if entity_canon == entity_canonical:
                    final_canonical = pipeline_canon
                    break
            final_unified[original] = final_canonical
        
        return final_unified
    
    def _generate_summary_report(self, results: Dict[str, Any], output_file: Path) -> None:
        """Generate markdown summary report"""
        with open(output_file, 'w') as f:
            f.write("# Optimized Entity Resolution Results\n\n")
            f.write(f"**Analysis Date**: {results['analysis_timestamp']}\n")
            f.write(f"**Total Execution Time**: {results['timing_stats'].get('total_workflow_time', 0):.1f} seconds\n\n")
            
            f.write("## Column-wise Results\n\n")
            for column, stats in results['statistics'].items():
                f.write(f"### {column}\n")
                f.write(f"- **Original Unique Entities**: {stats['original_unique_count']:,}\n")
                f.write(f"- **Canonical Entities**: {stats['canonical_count']:,}\n")
                f.write(f"- **Reduction**: {stats['reduction_percentage']:.1f}%\n\n")
            
            f.write("## Execution Timeline\n\n")
            for log_entry in results['execution_log']:
                timestamp = log_entry.get('timestamp', '')
                step = log_entry.get('step', '')
                details = log_entry.get('details', '')
                f.write(f"- **{timestamp}**: {step} - {details}\n")
    
    def _log_step(self, step: str, details: str = ""):
        """Log execution step with timestamp"""
        log_entry = {
            'timestamp': datetime.now().strftime('%H:%M:%S'),
            'step': step,
            'details': details
        }
        self.execution_log.append(log_entry)
        print(f"[{log_entry['timestamp']}] {step}: {details}")


def main():
    """Standalone testing"""
    import argparse
    
    parser = argparse.ArgumentParser(description='Optimized Entity Resolution System')
    parser.add_argument('--config', required=True, help='Configuration JSON file')
    parser.add_argument('--input', required=True, help='Input parquet file')
    parser.add_argument('--output', required=True, help='Output directory')
    
    args = parser.parse_args()
    
    resolver = OptimizedEntityResolver(args.config)
    results = resolver.run_complete_workflow(args.input, args.output)
    
    if results['success']:
        print(f"✅ Success! Overall reduction: {results['overall_reduction_percentage']:.1f}%")
        print(f"Generated files: {len(results['generated_files'])}")
    else:
        print(f"❌ Failed: {results['error']}")


if __name__ == "__main__":
    main()
