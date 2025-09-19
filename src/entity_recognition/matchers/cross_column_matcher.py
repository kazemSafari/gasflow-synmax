#!/usr/bin/env python3
"""
Cross-Column Matcher for Entity Resolution
Matches canonical entities across related columns using business logic
"""

from typing import Dict, List, Set, Tuple, Optional
from collections import defaultdict, Counter
import time
from rapidfuzz import fuzz
from rapidfuzz.distance import Levenshtein, JaroWinkler


class CrossColumnMatcher:
    """Cross-column entity matching with business domain knowledge"""
    
    def __init__(self, config: Dict):
        self.config = config.get('matching', {}).get('cross_column_matching', {})
        
        # Configuration
        self.cross_similarity_threshold = self.config.get('similarity_threshold', 0.8)
        self.exact_threshold = self.config.get('exact_threshold', 1.0)
        self.high_threshold = self.config.get('high_threshold', 0.9)
        
        # Business domain knowledge for cross-column relationships
        self.pipeline_entity_keywords = {
            'pipeline', 'transmission', 'transport', 'system', 'line', 'pipe'
        }
        
        self.entity_type_mappings = {
            'connecting_pipeline': 'pipeline_entity',
            'pipeline_name': 'pipeline_entity',
            'connecting_entity': 'general_entity',
            'loc_name': 'location'
        }
        
        print(f"🔗 CrossColumnMatcher initialized: threshold={self.cross_similarity_threshold}")
    
    def cross_match_canonicals(self, canonicals_a: List[str], canonicals_b: List[str], 
                              column_a: str, column_b: str) -> Dict[str, str]:
        """Match canonical entities between two columns"""
        
        print(f"🔗 Cross-matching {len(canonicals_a):,} vs {len(canonicals_b):,} canonicals "
              f"({column_a} ↔ {column_b})")
        start_time = time.time()
        
        if not canonicals_a or not canonicals_b:
            return {}
        
        # Create cross-matching using multiple strategies
        cross_mapping = {}
        
        # Strategy 1: Exact matching (case-insensitive)
        exact_matches = self._exact_cross_match(canonicals_a, canonicals_b)
        cross_mapping.update(exact_matches)
        
        # Strategy 2: High similarity fuzzy matching
        unmatched_a = [c for c in canonicals_a if c not in cross_mapping]
        unmatched_b = [c for c in canonicals_b if c not in cross_mapping.values()]
        
        if unmatched_a and unmatched_b:
            fuzzy_matches = self._fuzzy_cross_match(unmatched_a, unmatched_b)
            cross_mapping.update(fuzzy_matches)
        
        # Strategy 3: Business logic-based matching
        final_unmatched_a = [c for c in canonicals_a if c not in cross_mapping]
        final_unmatched_b = [c for c in canonicals_b if c not in cross_mapping.values()]
        
        if final_unmatched_a and final_unmatched_b:
            business_matches = self._business_logic_cross_match(
                final_unmatched_a, final_unmatched_b, column_a, column_b
            )
            cross_mapping.update(business_matches)
        
        cross_time = time.time() - start_time
        
        match_count = len(cross_mapping)
        match_rate = (match_count / min(len(canonicals_a), len(canonicals_b))) * 100
        
        print(f"   Cross-matching completed: {match_count} matches "
              f"({match_rate:.1f}% match rate) in {cross_time:.1f}s")
        
        return cross_mapping
    
    def _exact_cross_match(self, canonicals_a: List[str], canonicals_b: List[str]) -> Dict[str, str]:
        """Exact matching between canonical sets"""
        exact_matches = {}
        
        # Create lookup for case-insensitive exact matching
        b_lookup = {entity.strip().upper(): entity for entity in canonicals_b}
        
        for entity_a in canonicals_a:
            normalized_a = entity_a.strip().upper()
            
            if normalized_a in b_lookup:
                exact_matches[entity_a] = b_lookup[normalized_a]
        
        return exact_matches
    
    def _fuzzy_cross_match(self, canonicals_a: List[str], canonicals_b: List[str]) -> Dict[str, str]:
        """Fuzzy matching between canonical sets"""
        fuzzy_matches = {}
        used_b = set()
        
        for entity_a in canonicals_a:
            best_match = None
            best_score = 0
            
            for entity_b in canonicals_b:
                if entity_b in used_b:
                    continue
                
                # Calculate multiple similarity scores
                ratio_score = fuzz.ratio(entity_a, entity_b) / 100.0
                token_score = fuzz.token_sort_ratio(entity_a, entity_b) / 100.0
                jaro_score = JaroWinkler.similarity(entity_a, entity_b) / 100.0
                
                # Weighted combination
                combined_score = (ratio_score * 0.4 + token_score * 0.4 + jaro_score * 0.2)
                
                if combined_score >= self.cross_similarity_threshold and combined_score > best_score:
                    best_match = entity_b
                    best_score = combined_score
            
            if best_match:
                fuzzy_matches[entity_a] = best_match
                used_b.add(best_match)
        
        return fuzzy_matches
    
    def _business_logic_cross_match(self, canonicals_a: List[str], canonicals_b: List[str], 
                                   column_a: str, column_b: str) -> Dict[str, str]:
        """Business logic-based cross-column matching"""
        business_matches = {}
        
        # Special handling for pipeline-related columns
        if self._are_pipeline_related_columns(column_a, column_b):
            business_matches.update(
                self._pipeline_business_logic_match(canonicals_a, canonicals_b)
            )
        
        return business_matches
    
    def _are_pipeline_related_columns(self, column_a: str, column_b: str) -> bool:
        """Check if columns are pipeline-related and should use business logic"""
        pipeline_columns = {'pipeline_name', 'connecting_pipeline', 'connecting_entity'}
        return column_a in pipeline_columns and column_b in pipeline_columns
    
    def _pipeline_business_logic_match(self, canonicals_a: List[str], 
                                      canonicals_b: List[str]) -> Dict[str, str]:
        """Apply business logic for pipeline entity matching"""
        pipeline_matches = {}
        
        # Extract base company names and match on company basis
        a_companies = {}  # company_base -> full_name
        b_companies = {}  # company_base -> full_name
        
        for entity_a in canonicals_a:
            base_company = self._extract_company_base(entity_a)
            if base_company:
                a_companies[base_company] = entity_a
        
        for entity_b in canonicals_b:
            base_company = self._extract_company_base(entity_b)
            if base_company:
                b_companies[base_company] = entity_b
        
        # Match companies with same base
        for company_base, entity_a in a_companies.items():
            if company_base in b_companies:
                pipeline_matches[entity_a] = b_companies[company_base]
        
        # Try partial company matches for remaining entities
        unmatched_a = [e for e in canonicals_a if e not in pipeline_matches]
        unmatched_b = [e for e in canonicals_b if e not in pipeline_matches.values()]
        
        partial_matches = self._partial_company_match(unmatched_a, unmatched_b)
        pipeline_matches.update(partial_matches)
        
        return pipeline_matches
    
    def _extract_company_base(self, entity: str) -> Optional[str]:
        """Extract base company name for business logic matching"""
        if not entity:
            return None
        
        entity_clean = str(entity).strip().upper()
        
        # Remove common legal suffixes
        legal_suffixes = ['LLC', 'L.L.C.', 'INC.', 'INC', 'CORPORATION', 'CORP.', 'CORP',
                         'CO.', 'COMPANY', 'LP', 'L.P.', 'LTD', 'LTD.', 'LIMITED']
        
        for suffix in legal_suffixes:
            if entity_clean.endswith(' ' + suffix):
                entity_clean = entity_clean[:-len(suffix)-1].strip()
        
        # Remove common business descriptors  
        business_desc = ['PIPELINE', 'TRANSMISSION', 'SYSTEM', 'SYSTEMS', 'GAS', 
                        'NATURAL GAS', 'INTERSTATE', 'DISTRIBUTION']
        
        for desc in business_desc:
            if entity_clean.endswith(' ' + desc):
                entity_clean = entity_clean[:-len(desc)-1].strip()
        
        # Must have meaningful content left
        if len(entity_clean) > 2:
            return entity_clean
        else:
            return None
    
    def _partial_company_match(self, canonicals_a: List[str], 
                              canonicals_b: List[str]) -> Dict[str, str]:
        """Match companies with partial name overlap"""
        partial_matches = {}
        used_b = set()
        
        for entity_a in canonicals_a:
            company_base_a = self._extract_company_base(entity_a)
            if not company_base_a:
                continue
            
            # Look for partial matches
            best_match = None
            best_overlap = 0
            
            for entity_b in canonicals_b:
                if entity_b in used_b:
                    continue
                
                company_base_b = self._extract_company_base(entity_b)
                if not company_base_b:
                    continue
                
                # Calculate token overlap
                tokens_a = set(company_base_a.split())
                tokens_b = set(company_base_b.split())
                
                if tokens_a and tokens_b:
                    overlap = len(tokens_a.intersection(tokens_b))
                    total_unique = len(tokens_a.union(tokens_b))
                    overlap_ratio = overlap / total_unique
                    
                    # Require significant overlap for partial match
                    if overlap >= 2 and overlap_ratio >= 0.5 and overlap > best_overlap:
                        best_match = entity_b
                        best_overlap = overlap
            
            if best_match:
                partial_matches[entity_a] = best_match
                used_b.add(best_match)
        
        return partial_matches
    
    def get_cross_match_statistics(self, cross_mapping: Dict[str, str], 
                                  total_a: int, total_b: int) -> Dict[str, float]:
        """Get statistics about cross-column matching"""
        if not cross_mapping:
            return {
                'matches_found': 0,
                'match_rate_a': 0.0,
                'match_rate_b': 0.0,
                'overall_match_rate': 0.0
            }
        
        matches_found = len(cross_mapping)
        match_rate_a = (matches_found / total_a) if total_a > 0 else 0
        match_rate_b = (matches_found / total_b) if total_b > 0 else 0
        overall_match_rate = matches_found / max(total_a, total_b) if max(total_a, total_b) > 0 else 0
        
        return {
            'matches_found': matches_found,
            'match_rate_a': match_rate_a,
            'match_rate_b': match_rate_b,
            'overall_match_rate': overall_match_rate
        }
    
    def validate_cross_matches(self, cross_mapping: Dict[str, str], 
                              column_a: str, column_b: str) -> Dict[str, any]:
        """Validate cross-column matches using business rules"""
        validation_results = {
            'total_matches': len(cross_mapping),
            'valid_matches': 0,
            'suspicious_matches': [],
            'validation_warnings': []
        }
        
        for entity_a, entity_b in cross_mapping.items():
            # Check for obviously suspicious matches
            if self._is_suspicious_match(entity_a, entity_b):
                validation_results['suspicious_matches'].append((entity_a, entity_b))
            else:
                validation_results['valid_matches'] += 1
        
        # Add validation warnings
        if validation_results['suspicious_matches']:
            validation_results['validation_warnings'].append(
                f"Found {len(validation_results['suspicious_matches'])} suspicious matches"
            )
        
        return validation_results
    
    def _is_suspicious_match(self, entity_a: str, entity_b: str) -> bool:
        """Check if a cross-match looks suspicious"""
        # Very different lengths might be suspicious
        len_ratio = min(len(entity_a), len(entity_b)) / max(len(entity_a), len(entity_b))
        if len_ratio < 0.3:
            return True
        
        # Very low token similarity might be suspicious
        tokens_a = set(str(entity_a).upper().split())
        tokens_b = set(str(entity_b).upper().split())
        
        if tokens_a and tokens_b:
            jaccard = len(tokens_a.intersection(tokens_b)) / len(tokens_a.union(tokens_b))
            if jaccard < 0.2:
                return True
        
        return False


def main():
    """Test the cross-column matcher"""
    config = {
        'matching': {
            'cross_column_matching': {
                'similarity_threshold': 0.8,
                'exact_threshold': 1.0,
                'high_threshold': 0.9
            }
        }
    }
    
    # Test data - pipeline names and connecting pipelines
    pipeline_names = [
        "Kinder Morgan Louisiana Pipeline LLC",
        "ANR Pipeline Company", 
        "Natural Gas Pipeline Company of America",
        "Transcontinental Gas Pipe Line Company"
    ]
    
    connecting_pipelines = [
        "Kinder Morgan Louisiana",
        "ANR Pipeline Co.", 
        "NGPL",
        "Transco Pipeline"
    ]
    
    matcher = CrossColumnMatcher(config)
    results = matcher.cross_match_canonicals(
        pipeline_names, connecting_pipelines, 'pipeline_name', 'connecting_pipeline'
    )
    
    print(f"\n=== CROSS-COLUMN MATCHING RESULTS ===")
    for entity_a, entity_b in results.items():
        print(f"{entity_a} ↔ {entity_b}")
    
    stats = matcher.get_cross_match_statistics(results, len(pipeline_names), len(connecting_pipelines))
    print(f"\nStatistics: {stats}")
    
    validation = matcher.validate_cross_matches(results, 'pipeline_name', 'connecting_pipeline')
    print(f"Validation: {validation}")


if __name__ == "__main__":
    main()
