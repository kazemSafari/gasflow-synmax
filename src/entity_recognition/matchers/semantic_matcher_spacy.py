#!/usr/bin/env python3
"""
Semantic Matcher using spaCy for Entity Resolution
NER-based semantic matching with business domain knowledge
"""

import re
from typing import Dict, List, Set, Optional, Tuple
from collections import defaultdict, Counter
import time

# Optional spaCy import
try:
    import spacy
    from spacy.matcher import Matcher
    SPACY_AVAILABLE = True
except ImportError:
    SPACY_AVAILABLE = False
    spacy = None
    Matcher = None


class SemanticMatcherSpacy:
    """Semantic entity matching using spaCy and business domain knowledge"""
    
    def __init__(self, config: Dict):
        self.config = config.get('matching', {}).get('semantic_matching', {})
        
        # Configuration
        self.similarity_threshold = self.config.get('similarity_threshold', 0.7)
        self.use_spacy = self.config.get('use_spacy', True) and SPACY_AVAILABLE
        
        # Business domain patterns
        self.legal_entities = {
            'LLC', 'L.L.C.', 'Inc.', 'Inc', 'Corporation', 'Corp.', 'Corp',
            'Co.', 'Company', 'LP', 'L.P.', 'LTD', 'Ltd.', 'Limited'
        }
        
        self.business_descriptors = {
            'Pipeline', 'Gas', 'Transmission', 'Storage', 'System', 'Systems',
            'Distribution', 'Transport', 'Energy', 'Natural', 'Interstate'
        }
        
        self.geographic_patterns = [
            r'\b(North|South|East|West|Northern|Southern|Eastern|Western)\b',
            r'\b(Texas|Louisiana|Pennsylvania|Oklahoma|Colorado|New Mexico)\b',
            r'\b[A-Z]{2}\b'  # State abbreviations
        ]
        
        # Known acronym mappings
        self.known_acronyms = {
            'NGPL': ['Natural Gas Pipeline Company of America'],
            'PEPL': ['Panhandle Eastern Pipe Line Company'], 
            'ANR': ['ANR Pipeline Company'],
            'KML': ['Kinder Morgan Louisiana'],
            'TCP': ['TransCanada PipeLines'],
            'TRANSCO': ['Transcontinental Gas Pipe Line Company']
        }
        
        # Initialize spaCy if available
        self.nlp = None
        self.matcher = None
        
        if self.use_spacy:
            try:
                self.nlp = spacy.load("en_core_web_sm")
                self.matcher = Matcher(self.nlp.vocab)
                self._setup_spacy_patterns()
                print(f"🧠 SemanticMatcherSpacy initialized with spaCy NER")
            except OSError:
                print(f"⚠️  spaCy model not found, using regex-only semantic matching")
                self.use_spacy = False
                self.nlp = None
        else:
            print(f"🧠 SemanticMatcherSpacy initialized with regex-only matching")
    
    def semantic_match_unique_values(self, unique_values: List[str], column_name: str) -> Dict[str, List[str]]:
        """Semantic matching using spaCy NER and business domain patterns"""
        if len(unique_values) < 2:
            return {}
        
        print(f"🧠 Semantic matching {len(unique_values):,} remaining unique values for {column_name}")
        start_time = time.time()
        
        # Clean entities
        clean_entities = [str(entity).strip() for entity in unique_values if entity and str(entity).strip()]
        clean_entities = list(set(clean_entities))
        
        if len(clean_entities) < 2:
            return {}
        
        # Extract semantic features for each entity
        entity_features = {}
        for entity in clean_entities:
            entity_features[entity] = self._extract_semantic_features(entity)
        
        # Group entities by semantic similarity
        semantic_groups = self._create_semantic_groups(entity_features)
        
        processing_time = time.time() - start_time
        
        total_groups = len(semantic_groups)
        entities_grouped = sum(len(variants) for variants in semantic_groups.values())
        reduction = (1 - total_groups / len(clean_entities)) * 100 if len(clean_entities) > 0 else 0
        
        print(f"   Semantic matching completed: {len(clean_entities):,} → {total_groups:,} groups "
              f"({reduction:.1f}% reduction) in {processing_time:.1f}s")
        
        return semantic_groups
    
    def _extract_semantic_features(self, entity: str) -> Dict[str, any]:
        """Extract semantic features from entity name"""
        features = {
            'original': entity,
            'normalized': self._normalize_entity(entity),
            'base_company': self._extract_base_company(entity),
            'legal_entities': self._extract_legal_entities(entity),
            'business_descriptors': self._extract_business_descriptors(entity),
            'geographic_terms': self._extract_geographic_terms(entity),
            'is_acronym': self._is_potential_acronym(entity),
            'tokens': self._extract_meaningful_tokens(entity),
            'entity_type': self._classify_entity_type(entity)
        }
        
        # Add spaCy-based features if available
        if self.use_spacy and self.nlp:
            features.update(self._extract_spacy_features(entity))
        
        return features
    
    def _extract_spacy_features(self, entity: str) -> Dict[str, any]:
        """Extract features using spaCy NER"""
        doc = self.nlp(entity)
        
        spacy_features = {
            'named_entities': [(ent.text, ent.label_) for ent in doc.ents],
            'org_entities': [ent.text for ent in doc.ents if ent.label_ == 'ORG'],
            'gpe_entities': [ent.text for ent in doc.ents if ent.label_ == 'GPE'],  # Geopolitical entities
            'pos_tags': [(token.text, token.pos_) for token in doc],
            'noun_phrases': [chunk.text for chunk in doc.noun_chunks]
        }
        
        return spacy_features
    
    def _create_semantic_groups(self, entity_features: Dict[str, Dict]) -> Dict[str, List[str]]:
        """Create semantic groups based on extracted features"""
        groups = {}
        
        # Group by base company name similarity
        base_company_groups = self._group_by_base_company(entity_features)
        groups.update(base_company_groups)
        
        # Group by acronym expansion
        acronym_groups = self._group_by_acronyms(entity_features)
        groups.update(acronym_groups)
        
        # Group by entity type and semantic similarity
        remaining_entities = set(entity_features.keys())
        for group_entities in groups.values():
            remaining_entities -= set(group_entities)
        
        if remaining_entities:
            type_groups = self._group_by_entity_type_similarity(
                {k: v for k, v in entity_features.items() if k in remaining_entities}
            )
            groups.update(type_groups)
        
        return groups
    
    def _group_by_base_company(self, entity_features: Dict[str, Dict]) -> Dict[str, List[str]]:
        """Group entities by base company name"""
        base_company_groups = defaultdict(list)
        
        for entity, features in entity_features.items():
            base_company = features.get('base_company', '').strip().upper()
            if base_company and len(base_company) > 2:  # Skip very short base names
                base_company_groups[base_company].append(entity)
        
        # Convert to canonical groups (only groups with multiple entities)
        canonical_groups = {}
        for base_company, entities in base_company_groups.items():
            if len(entities) > 1:
                canonical = self._select_canonical_entity(entities)
                canonical_groups[canonical] = entities
        
        return canonical_groups
    
    def _group_by_acronyms(self, entity_features: Dict[str, Dict]) -> Dict[str, List[str]]:
        """Group entities by known acronym expansions"""
        acronym_groups = {}
        
        # Check known acronyms
        for entity, features in entity_features.items():
            if features.get('is_acronym'):
                entity_upper = entity.upper().strip()
                
                # Check if it matches known acronyms
                for acronym, expansions in self.known_acronyms.items():
                    if entity_upper == acronym:
                        # Find potential expansions in the entity set
                        expansion_matches = []
                        for other_entity, other_features in entity_features.items():
                            if other_entity != entity:
                                for expansion in expansions:
                                    if self._entities_semantically_similar(expansion, other_entity):
                                        expansion_matches.append(other_entity)
                        
                        if expansion_matches:
                            # Create group with acronym and expansions
                            canonical = self._select_canonical_entity([entity] + expansion_matches)
                            acronym_groups[canonical] = [entity] + expansion_matches
        
        return acronym_groups
    
    def _group_by_entity_type_similarity(self, entity_features: Dict[str, Dict]) -> Dict[str, List[str]]:
        """Group remaining entities by type and token similarity"""
        # Group by entity type first
        type_groups = defaultdict(list)
        for entity, features in entity_features.items():
            entity_type = features.get('entity_type', 'unknown')
            type_groups[entity_type].append(entity)
        
        semantic_groups = {}
        
        # Within each type, find token-similar entities
        for entity_type, entities in type_groups.items():
            if len(entities) < 2:
                continue
            
            # Calculate token similarity between entities
            similarity_groups = self._cluster_by_token_similarity(
                {e: entity_features[e] for e in entities}
            )
            
            semantic_groups.update(similarity_groups)
        
        return semantic_groups
    
    def _cluster_by_token_similarity(self, entity_features: Dict[str, Dict]) -> Dict[str, List[str]]:
        """Cluster entities by token similarity"""
        entities = list(entity_features.keys())
        similarity_graph = defaultdict(set)
        
        # Build similarity graph
        for i, entity1 in enumerate(entities):
            tokens1 = set(entity_features[entity1].get('tokens', []))
            
            for j, entity2 in enumerate(entities[i+1:], i+1):
                tokens2 = set(entity_features[entity2].get('tokens', []))
                
                # Calculate Jaccard similarity
                if tokens1 and tokens2:
                    intersection = tokens1.intersection(tokens2)
                    union = tokens1.union(tokens2)
                    similarity = len(intersection) / len(union)
                    
                    if similarity >= self.similarity_threshold:
                        similarity_graph[entity1].add(entity2)
                        similarity_graph[entity2].add(entity1)
        
        # Find connected components
        visited = set()
        clusters = {}
        
        for entity in entities:
            if entity not in visited:
                cluster = []
                stack = [entity]
                
                while stack:
                    current = stack.pop()
                    if current not in visited:
                        visited.add(current)
                        cluster.append(current)
                        
                        for neighbor in similarity_graph[current]:
                            if neighbor not in visited:
                                stack.append(neighbor)
                
                # Only create groups with multiple entities
                if len(cluster) > 1:
                    canonical = self._select_canonical_entity(cluster)
                    clusters[canonical] = cluster
        
        return clusters
    
    def _setup_spacy_patterns(self):
        """Setup spaCy matcher patterns for business entities"""
        if not self.matcher:
            return
        
        # Company patterns
        company_pattern = [{"LOWER": {"IN": ["company", "corp", "corporation", "inc", "llc"]}},
                          {"IS_ALPHA": True, "OP": "?"}]
        self.matcher.add("COMPANY", [company_pattern])
        
        # Pipeline patterns  
        pipeline_pattern = [{"LOWER": "pipeline"}, 
                           {"LOWER": {"IN": ["company", "corp", "llc"]}, "OP": "?"}]
        self.matcher.add("PIPELINE", [pipeline_pattern])
        
        # Gas patterns
        gas_pattern = [{"LOWER": {"IN": ["gas", "natural"]}}, 
                      {"LOWER": {"IN": ["gas", "pipeline", "transmission"]}, "OP": "?"}]
        self.matcher.add("GAS", [gas_pattern])
    
    def _normalize_entity(self, entity: str) -> str:
        """Normalize entity name"""
        if not entity:
            return ""
        
        # Basic normalization
        normalized = str(entity).strip()
        normalized = re.sub(r'\s+', ' ', normalized)  # Multiple spaces to single
        return normalized
    
    def _extract_base_company(self, entity: str) -> str:
        """Extract base company name by removing legal and business suffixes"""
        if not entity:
            return ""
        
        base = self._normalize_entity(entity)
        
        # Remove legal entity suffixes
        for suffix in self.legal_entities:
            pattern = rf'\s+{re.escape(suffix)}$'
            base = re.sub(pattern, '', base, flags=re.IGNORECASE)
        
        # Remove business suffixes
        for descriptor in ['Pipeline', 'Company', 'System', 'Systems']:
            pattern = rf'\s+{descriptor}$'
            base = re.sub(pattern, '', base, flags=re.IGNORECASE)
        
        return base.strip()
    
    def _extract_legal_entities(self, entity: str) -> List[str]:
        """Extract legal entity suffixes"""
        found = []
        for legal_entity in self.legal_entities:
            if legal_entity.upper() in str(entity).upper():
                found.append(legal_entity)
        return found
    
    def _extract_business_descriptors(self, entity: str) -> List[str]:
        """Extract business descriptors"""
        found = []
        for descriptor in self.business_descriptors:
            if descriptor.upper() in str(entity).upper():
                found.append(descriptor)
        return found
    
    def _extract_geographic_terms(self, entity: str) -> List[str]:
        """Extract geographic terms"""
        found = []
        for pattern in self.geographic_patterns:
            matches = re.findall(pattern, str(entity), re.IGNORECASE)
            found.extend(matches)
        return list(set(found))
    
    def _is_potential_acronym(self, entity: str) -> bool:
        """Check if entity looks like an acronym"""
        entity_clean = str(entity).strip()
        return (len(entity_clean) <= 6 and 
                entity_clean.isupper() and 
                entity_clean.isalpha())
    
    def _extract_meaningful_tokens(self, entity: str) -> List[str]:
        """Extract meaningful tokens from entity name"""
        tokens = re.findall(r'\b\w+\b', str(entity))
        
        # Filter out stop words and short tokens
        stop_words = {'THE', 'OF', 'AND', 'A', 'AN', 'IN', 'ON', 'AT', '&'}
        meaningful = [token.upper() for token in tokens 
                     if len(token) > 2 and token.upper() not in stop_words]
        
        return meaningful
    
    def _classify_entity_type(self, entity: str) -> str:
        """Classify entity type based on patterns"""
        entity_upper = str(entity).upper()
        
        if any(term in entity_upper for term in ['PIPELINE', 'TRANSMISSION']):
            return 'pipeline_company'
        elif any(term in entity_upper for term in ['UTILITY', 'ELECTRIC', 'MUNICIPAL']):
            return 'utility_company'
        elif any(term in entity_upper for term in ['STORAGE', 'CAVERN']):
            return 'storage_facility'
        elif any(term in entity_upper for term in ['DELIVERY', 'RECEIPT', 'POINT']):
            return 'delivery_point'
        else:
            return 'general_entity'
    
    def _entities_semantically_similar(self, entity1: str, entity2: str) -> bool:
        """Check if two entities are semantically similar"""
        # Simple similarity check based on token overlap
        tokens1 = set(self._extract_meaningful_tokens(entity1))
        tokens2 = set(self._extract_meaningful_tokens(entity2))
        
        if not tokens1 or not tokens2:
            return False
        
        intersection = tokens1.intersection(tokens2)
        union = tokens1.union(tokens2)
        
        jaccard_similarity = len(intersection) / len(union)
        return jaccard_similarity >= self.similarity_threshold
    
    def _select_canonical_entity(self, entities: List[str]) -> str:
        """Select the most canonical entity from a group"""
        if not entities:
            return ""
        
        if len(entities) == 1:
            return entities[0]
        
        # Score entities for canonicality
        def score_entity(entity: str) -> float:
            score = 0
            
            # Prefer longer names (more information)
            score += len(entity) * 0.2
            
            # Prefer names with legal entities (more formal)
            if any(legal in entity for legal in self.legal_entities):
                score += 15
            
            # Prefer names with business descriptors
            business_desc_count = sum(1 for desc in self.business_descriptors if desc in entity)
            score += business_desc_count * 5
            
            # Prefer proper case
            if entity.istitle():
                score += 10
            elif entity.isupper():
                score -= 5
            
            # Penalize acronyms for canonical names
            if self._is_potential_acronym(entity):
                score -= 20
            
            return score
        
        return max(entities, key=score_entity)


def main():
    """Test the semantic matcher"""
    config = {
        'matching': {
            'semantic_matching': {
                'similarity_threshold': 0.7,
                'use_spacy': True
            }
        }
    }
    
    test_entities = [
        "Kinder Morgan Louisiana Pipeline LLC",
        "Kinder Morgan Louisiana",
        "KML", 
        "Natural Gas Pipeline Company of America LLC",
        "NGPL",
        "ANR Pipeline Company",
        "ANR",
        "City Gas Utility",
        "Municipal Gas Company",
        "Interstate Pipeline System",
        "Regional Gas Transmission"
    ]
    
    matcher = SemanticMatcherSpacy(config)
    results = matcher.semantic_match_unique_values(test_entities, "test_column")
    
    print(f"\n=== SEMANTIC MATCHING RESULTS ===")
    for canonical, variants in results.items():
        print(f"Canonical: {canonical}")
        for variant in variants:
            print(f"  → {variant}")
        print()


if __name__ == "__main__":
    main()
