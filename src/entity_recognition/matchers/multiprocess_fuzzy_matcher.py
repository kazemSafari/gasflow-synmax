#!/usr/bin/env python3
"""
Multiprocess Fuzzy Matcher for Entity Resolution
Using process pools for performance on large unique value sets
"""

import multiprocessing as mp
from concurrent.futures import ProcessPoolExecutor, as_completed
from typing import Dict, List, Set, Tuple, Optional
from collections import defaultdict
import itertools
import time
from rapidfuzz import fuzz
from rapidfuzz.distance import Levenshtein, JaroWinkler
import numpy as np


def fuzzy_compare_chunk(args: Tuple[List[str], List[str], Dict[str, float], str]) -> Dict[str, List[Tuple[str, str, float]]]:
    """Compare a chunk of entity pairs using fuzzy matching algorithms"""
    entities_a, entities_b, thresholds, method = args
    
    matches = defaultdict(list)
    
    for entity_a in entities_a:
        for entity_b in entities_b:
            if entity_a == entity_b:
                continue
                
            # Calculate similarity based on method
            if method == 'levenshtein':
                similarity = Levenshtein.similarity(entity_a, entity_b) / max(len(entity_a), len(entity_b))
            elif method == 'jaro_winkler':
                similarity = JaroWinkler.similarity(entity_a, entity_b) / 100.0
            elif method == 'ratio':
                similarity = fuzz.ratio(entity_a, entity_b) / 100.0
            elif method == 'token_sort':
                similarity = fuzz.token_sort_ratio(entity_a, entity_b) / 100.0
            else:
                similarity = fuzz.ratio(entity_a, entity_b) / 100.0
            
            # Check against threshold
            if similarity >= thresholds.get('fuzzy_threshold', 0.8):
                matches[entity_a].append((entity_b, similarity))
    
    return dict(matches)


class MultiprocessFuzzyMatcher:
    """Fuzzy matching using multiprocessing for performance"""
    
    def __init__(self, config: Dict):
        self.config = config.get('matching', {}).get('fuzzy_matching', {})
        
        # Configuration
        self.fuzzy_threshold = self.config.get('similarity_threshold', 0.8)
        self.chunk_size = self.config.get('chunk_size', 100)
        self.max_workers = min(mp.cpu_count(), self.config.get('max_workers', mp.cpu_count()))
        self.method = self.config.get('method', 'ratio')
        
        # Thresholds for different algorithms
        self.thresholds = {
            'fuzzy_threshold': self.fuzzy_threshold,
            'high_similarity': 0.9,
            'medium_similarity': 0.8
        }
        
        print(f"🔧 MultiprocessFuzzyMatcher initialized: {self.max_workers} workers, threshold={self.fuzzy_threshold}")
    
    def fuzzy_match_unique_values(self, unique_values: List[str], column_name: str) -> Dict[str, List[str]]:
        """Fuzzy match unique values using multiprocessing"""
        if len(unique_values) < 2:
            return {}
        
        print(f"🔍 Fuzzy matching {len(unique_values):,} unique values for {column_name}")
        start_time = time.time()
        
        # Clean and prepare entities
        clean_entities = [str(entity).strip() for entity in unique_values if entity and str(entity).strip()]
        clean_entities = list(set(clean_entities))  # Remove any duplicates after cleaning
        
        if len(clean_entities) < 2:
            return {}
        
        print(f"   Processed {len(clean_entities):,} clean entities")
        
        # Create chunks for multiprocessing
        chunks = self._create_comparison_chunks(clean_entities)
        print(f"   Created {len(chunks)} comparison chunks")
        
        # Process chunks in parallel
        all_matches = defaultdict(list)
        
        with ProcessPoolExecutor(max_workers=self.max_workers) as executor:
            # Submit all chunk jobs
            future_to_chunk = {}
            for i, chunk in enumerate(chunks):
                args = (chunk[0], chunk[1], self.thresholds, self.method)
                future = executor.submit(fuzzy_compare_chunk, args)
                future_to_chunk[future] = i
            
            # Collect results as they complete
            completed = 0
            for future in as_completed(future_to_chunk):
                chunk_matches = future.result()
                
                # Merge chunk results
                for entity, matches in chunk_matches.items():
                    all_matches[entity].extend(matches)
                
                completed += 1
                if completed % max(1, len(chunks) // 10) == 0:
                    print(f"   Completed {completed}/{len(chunks)} chunks ({completed/len(chunks)*100:.1f}%)")
        
        # Convert similarity matches to canonical groups
        canonical_groups = self._create_canonical_groups(all_matches, clean_entities)
        
        processing_time = time.time() - start_time
        
        total_groups = len(canonical_groups)
        total_entities_grouped = sum(len(variants) for variants in canonical_groups.values())
        reduction = (1 - total_groups / len(clean_entities)) * 100 if len(clean_entities) > 0 else 0
        
        print(f"   Fuzzy matching completed: {len(clean_entities):,} → {total_groups:,} groups "
              f"({reduction:.1f}% reduction) in {processing_time:.1f}s")
        
        return canonical_groups
    
    def _create_comparison_chunks(self, entities: List[str]) -> List[Tuple[List[str], List[str]]]:
        """Create chunks for efficient parallel processing"""
        if len(entities) <= self.chunk_size:
            # Small dataset - single chunk comparing all pairs
            return [(entities, entities)]
        
        chunks = []
        
        # Create overlapping chunks to ensure all comparisons are made
        for i in range(0, len(entities), self.chunk_size):
            chunk_a = entities[i:i + self.chunk_size]
            
            # For each chunk, compare with all remaining entities
            for j in range(i, len(entities), self.chunk_size):
                chunk_b = entities[j:j + self.chunk_size]
                
                if i == j:
                    # Same chunk - compare internally
                    chunks.append((chunk_a, chunk_b))
                elif i < j:
                    # Different chunks - compare across
                    chunks.append((chunk_a, chunk_b))
        
        return chunks
    
    def _create_canonical_groups(self, similarity_matches: Dict[str, List[Tuple[str, str, float]]], 
                                all_entities: List[str]) -> Dict[str, List[str]]:
        """Create canonical groups from similarity matches using graph-based clustering"""
        
        # Build similarity graph
        graph = defaultdict(set)
        
        for entity, matches in similarity_matches.items():
            for match_entity, similarity in matches:
                if similarity >= self.fuzzy_threshold:
                    graph[entity].add(match_entity)
                    graph[match_entity].add(entity)
        
        # Find connected components (groups of similar entities)
        visited = set()
        canonical_groups = {}
        
        for entity in all_entities:
            if entity not in visited:
                # Find connected component using DFS
                component = []
                stack = [entity]
                
                while stack:
                    current = stack.pop()
                    if current not in visited:
                        visited.add(current)
                        component.append(current)
                        
                        # Add connected entities to stack
                        for neighbor in graph[current]:
                            if neighbor not in visited:
                                stack.append(neighbor)
                
                # Select canonical entity for this group
                if len(component) > 1:
                    canonical = self._select_canonical_entity(component)
                    canonical_groups[canonical] = component
                # Single entities don't need to be in groups for fuzzy matching
        
        return canonical_groups
    
    def _select_canonical_entity(self, entities: List[str]) -> str:
        """Select the best canonical entity from a group"""
        if not entities:
            return ""
        
        if len(entities) == 1:
            return entities[0]
        
        # Scoring criteria for canonical selection
        def score_entity(entity: str) -> float:
            score = 0.0
            
            # Prefer longer names (more descriptive)
            score += len(entity) * 0.1
            
            # Prefer proper case over all caps or lowercase
            if entity.istitle():
                score += 10
            elif entity.isupper():
                score -= 5
            elif entity.islower():
                score -= 2
            
            # Prefer names with business indicators
            business_terms = ['Company', 'LLC', 'Inc', 'Corporation', 'Pipeline', 'Gas', 'Energy']
            for term in business_terms:
                if term in entity:
                    score += 5
                    break
            
            # Penalize names with numbers or special characters (likely codes)
            if any(char.isdigit() for char in entity):
                score -= 3
            
            if any(char in entity for char in ['_', '-', '/', '\\']):
                score -= 2
            
            return score
        
        # Return entity with highest score
        best_entity = max(entities, key=score_entity)
        return best_entity
    
    def get_matching_statistics(self, canonical_groups: Dict[str, List[str]], 
                               original_count: int) -> Dict[str, float]:
        """Get statistics about the fuzzy matching results"""
        if not canonical_groups:
            return {
                'groups_created': 0,
                'entities_grouped': 0,
                'reduction_ratio': 0.0,
                'average_group_size': 0.0
            }
        
        total_groups = len(canonical_groups)
        entities_grouped = sum(len(variants) for variants in canonical_groups.values())
        reduction_ratio = (1 - total_groups / original_count) if original_count > 0 else 0
        avg_group_size = entities_grouped / total_groups if total_groups > 0 else 0
        
        return {
            'groups_created': total_groups,
            'entities_grouped': entities_grouped,
            'reduction_ratio': reduction_ratio,
            'average_group_size': avg_group_size
        }


def main():
    """Test the multiprocess fuzzy matcher"""
    # Test configuration
    config = {
        'matching': {
            'fuzzy_matching': {
                'similarity_threshold': 0.8,
                'chunk_size': 50,
                'max_workers': 4,
                'method': 'ratio'
            }
        }
    }
    
    # Test data
    test_entities = [
        "Kinder Morgan Louisiana Pipeline LLC",
        "Kinder Morgan Louisiana Pipeline",  
        "Kinder Morgan Louisiana",
        "KINDER MORGAN LOUISIANA PIPELINE LLC",
        "ANR Pipeline Company",
        "ANR Pipeline Co.",
        "ANR PIPELINE COMPANY", 
        "Transcontinental Gas Pipe Line Company",
        "Transco",
        "TRANSCONTINENTAL GAS PIPE LINE",
        "Natural Gas Pipeline Company of America",
        "NGPL",
        "Alliance Pipeline LP",
        "Alliance Pipeline LTD"
    ]
    
    # Test fuzzy matching
    matcher = MultiprocessFuzzyMatcher(config)
    results = matcher.fuzzy_match_unique_values(test_entities, "test_column")
    
    print(f"\n=== FUZZY MATCHING RESULTS ===")
    for canonical, variants in results.items():
        print(f"Canonical: {canonical}")
        for variant in variants:
            print(f"  → {variant}")
        print()
    
    stats = matcher.get_matching_statistics(results, len(test_entities))
    print(f"Statistics: {stats}")


if __name__ == "__main__":
    main()
