"""
Entity Resolution System
Multi-stage entity resolution with external registry integration
"""

from .core.optimized_entity_resolver import OptimizedEntityResolver
from .matchers.multiprocess_fuzzy_matcher import MultiprocessFuzzyMatcher
from .matchers.semantic_matcher_spacy import SemanticMatcherSpacy
from .matchers.cross_column_matcher import CrossColumnMatcher

__version__ = "2.0.0"
__description__ = "Entity resolution system with multiprocessing and semantic matching"

__all__ = [
    'OptimizedEntityResolver',
    'MultiprocessFuzzyMatcher', 
    'SemanticMatcherSpacy',
    'CrossColumnMatcher'
]
