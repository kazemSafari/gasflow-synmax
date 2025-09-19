#!/usr/bin/env python3
"""
Enhanced Pipeline Incident Search - Comparison Study

Compares multiple search approaches to maximize incident discovery:
1. My original standard industry keywords
2. Expanded vocabulary from temp-news-feed-search
3. Multiple search strategies combined

Goal: Find the maximum number of relevant pipeline incidents since 2022
"""

import json
import pandas as pd
from pathlib import Path
from datetime import datetime
from typing import List, Dict, Any
import argparse

# Setup paths
REPO_ROOT = Path(__file__).resolve().parents[1]
CONFIG_DIR = REPO_ROOT / "config"
OUT_DIR = REPO_ROOT / "results" / "news_search" / "search_comparison"
OUT_DIR.mkdir(parents=True, exist_ok=True)

# My original keywords (proven to find 5 incidents)
ORIGINAL_KEYWORDS = {
    "operational_failures": ["shutdown", "outage", "disruption", "curtailment", "force majeure"],
    "physical_incidents": ["leak", "spill", "rupture", "explosion", "fire", "breach"],
    "regulatory_issues": ["PHMSA", "FERC", "DOT", "EPA", "violation", "inspection"],
    "security_events": ["sabotage", "attack", "terrorism", "cyber attack"],
    "environmental_impact": ["contamination", "cleanup", "remediation", "environmental impact"]
}

class EnhancedIncidentSearcher:
    """Compare different search approaches for maximum incident discovery"""
    
    def __init__(self):
        self.results = {
            "original_approach": [],
            "expanded_vocabulary": [],
            "combined_approach": [],
            "specialized_searches": []
        }
        
    def load_expanded_keywords(self) -> Dict:
        """Load the expanded vocabulary from temp-news-feed-search"""
        try:
            with open(CONFIG_DIR / "gas_incident_keywords.json", 'r') as f:
                expanded = json.load(f)
            return expanded
        except Exception as e:
            print(f"Error loading expanded keywords: {e}")
            return {"domains": {}}
    
    def create_original_queries(self, pipeline_names: List[str]) -> List[Dict]:
        """Create queries using my original approach"""
        queries = []
        for pipeline in pipeline_names:
            for category, keywords in ORIGINAL_KEYWORDS.items():
                # High-impact search pattern
                query = f'"{pipeline}" ({" OR ".join(keywords[:3])}) 2022 OR 2023 OR 2024'
                queries.append({
                    "pipeline": pipeline,
                    "query": query,
                    "approach": "original",
                    "category": category,
                    "keywords": keywords[:3]
                })
        return queries
    
    def create_expanded_queries(self, pipeline_names: List[str], expanded_keywords: Dict) -> List[Dict]:
        """Create queries using expanded vocabulary"""
        queries = []
        domains = expanded_keywords.get("domains", {})
        context_terms = expanded_keywords.get("context_terms", ["natural gas", "pipeline"])
        
        for pipeline in pipeline_names:
            for domain_name, keywords in domains.items():
                # Use top 4 keywords per domain for focused searches
                top_keywords = keywords[:4]
                context = " OR ".join(context_terms[:2])  # Keep it focused
                
                query = f'"{pipeline}" ({" OR ".join(top_keywords)}) ({context}) since:2022'
                queries.append({
                    "pipeline": pipeline,
                    "query": query,
                    "approach": "expanded",
                    "category": domain_name,
                    "keywords": top_keywords
                })
        return queries
    
    def create_specialized_queries(self, pipeline_names: List[str]) -> List[Dict]:
        """Create highly specialized queries for specific incident types"""
        specialized_patterns = [
            # Weather-related incidents (expanded vocabulary strength)
            ('weather_incidents', '"{}" (hurricane OR winter storm OR flooding OR wildfire OR extreme weather) pipeline 2022..2024'),
            
            # Financial/market impact incidents  
            ('market_impact', '"{}" (force majeure OR capacity curtailment OR trading halt OR shortage) natural gas 2022..2024'),
            
            # Cyber security incidents (new category)
            ('cyber_security', '"{}" (cyberattack OR ransomware OR SCADA failure OR control system) pipeline 2022..2024'),
            
            # Regulatory enforcement (detailed)
            ('regulatory_enforcement', '"{}" (FERC order OR PHMSA violation OR EPA action OR penalty OR fine) 2022..2024'),
            
            # Human safety incidents
            ('safety_incidents', '"{}" (fatality OR injury OR evacuation OR emergency response OR OSHA) pipeline 2022..2024'),
            
            # Infrastructure interdependency
            ('grid_interdependency', '"{}" (power outage OR blackout OR refinery outage OR LNG terminal) 2022..2024'),
            
            # Third-party damage (expanded detail)
            ('third_party_damage', '"{}" (excavation damage OR construction accident OR vehicle impact OR third-party strike) 2022..2024'),
            
            # Geopolitical incidents
            ('geopolitical', '"{}" (sanctions OR embargo OR sabotage OR terrorism OR military) pipeline 2022..2024')
        ]
        
        queries = []
        for pipeline in pipeline_names:
            for category, pattern in specialized_patterns:
                query = pattern.format(pipeline)
                queries.append({
                    "pipeline": pipeline,
                    "query": query,
                    "approach": "specialized",
                    "category": category,
                    "pattern": pattern
                })
        return queries
    
    def create_combined_mega_queries(self, pipeline_names: List[str]) -> List[Dict]:
        """Create comprehensive queries combining all approaches"""
        queries = []
        
        # Mega incident query - combines most likely incident terms
        mega_incident_terms = [
            "leak", "explosion", "fire", "rupture", "shutdown", "outage", 
            "accident", "emergency", "evacuation", "force majeure", "sabotage"
        ]
        
        # Mega regulatory query - all regulatory bodies and actions
        mega_regulatory_terms = [
            "PHMSA", "FERC", "DOT", "EPA", "OSHA", "violation", "penalty", 
            "fine", "order", "enforcement", "investigation"
        ]
        
        # Mega environmental query - all environmental impacts
        mega_environmental_terms = [
            "spill", "contamination", "cleanup", "environmental", "methane release",
            "greenhouse gas", "wildlife impact", "water contamination"
        ]
        
        for pipeline in pipeline_names:
            # Comprehensive incident search
            incident_query = f'"{pipeline}" ({" OR ".join(mega_incident_terms)}) 2022 OR 2023 OR 2024'
            queries.append({
                "pipeline": pipeline,
                "query": incident_query,
                "approach": "combined_mega",
                "category": "all_incidents",
                "terms_count": len(mega_incident_terms)
            })
            
            # Comprehensive regulatory search
            regulatory_query = f'"{pipeline}" ({" OR ".join(mega_regulatory_terms)}) 2022 OR 2023 OR 2024'
            queries.append({
                "pipeline": pipeline,
                "query": regulatory_query,
                "approach": "combined_mega", 
                "category": "all_regulatory",
                "terms_count": len(mega_regulatory_terms)
            })
            
            # Comprehensive environmental search
            env_query = f'"{pipeline}" ({" OR ".join(mega_environmental_terms)}) 2022 OR 2023 OR 2024'
            queries.append({
                "pipeline": pipeline,
                "query": env_query,
                "approach": "combined_mega",
                "category": "all_environmental", 
                "terms_count": len(mega_environmental_terms)
            })
        
        return queries
    
    def save_comparison_results(self, all_queries: List[Dict]):
        """Save comprehensive comparison of all approaches"""
        
        # Group queries by approach
        by_approach = {}
        for query in all_queries:
            approach = query["approach"]
            if approach not in by_approach:
                by_approach[approach] = []
            by_approach[approach].append(query)
        
        # Create summary statistics
        summary = {
            "comparison_timestamp": datetime.now().isoformat(),
            "total_queries_generated": len(all_queries),
            "approaches_compared": list(by_approach.keys()),
            "approach_statistics": {}
        }
        
        for approach, queries in by_approach.items():
            pipelines = set(q["pipeline"] for q in queries)
            categories = set(q["category"] for q in queries)
            
            summary["approach_statistics"][approach] = {
                "query_count": len(queries),
                "pipeline_count": len(pipelines),
                "category_count": len(categories),
                "categories": list(categories),
                "sample_queries": queries[:3]  # First 3 as examples
            }
        
        # Save detailed queries
        queries_file = OUT_DIR / "all_search_queries_comparison.jsonl"
        with open(queries_file, 'w') as f:
            for query in all_queries:
                f.write(json.dumps(query) + '\n')
        
        # Save summary
        summary_file = OUT_DIR / "search_approach_comparison.json"
        with open(summary_file, 'w') as f:
            json.dump(summary, f, indent=2)
        
        # Save CSV for analysis
        df = pd.DataFrame(all_queries)
        csv_file = OUT_DIR / "search_queries_comparison.csv"
        df.to_csv(csv_file, index=False)
        
        return summary

def main():
    """Main comparison function"""
    parser = argparse.ArgumentParser(description="Compare search approaches for maximum incident discovery")
    parser.add_argument("--pipelines", nargs="+", 
                       default=["Colonial Pipeline", "Keystone Pipeline", "Tennessee Gas Pipeline", 
                               "ANR Pipeline Company", "Algonquin Gas Transmission"],
                       help="Pipeline names to search")
    args = parser.parse_args()
    
    searcher = EnhancedIncidentSearcher()
    
    print(f"Enhanced Pipeline Incident Search Comparison")
    print(f"=" * 60)
    print(f"Target pipelines: {len(args.pipelines)}")
    
    # Load expanded vocabulary
    expanded_keywords = searcher.load_expanded_keywords()
    expanded_domains = len(expanded_keywords.get("domains", {}))
    print(f"Expanded vocabulary domains: {expanded_domains}")
    
    # Generate all query approaches
    all_queries = []
    
    # 1. Original approach (proven to find 5 incidents)
    original_queries = searcher.create_original_queries(args.pipelines)
    all_queries.extend(original_queries)
    print(f"Original approach queries: {len(original_queries)}")
    
    # 2. Expanded vocabulary approach
    expanded_queries = searcher.create_expanded_queries(args.pipelines, expanded_keywords)
    all_queries.extend(expanded_queries)
    print(f"Expanded vocabulary queries: {len(expanded_queries)}")
    
    # 3. Specialized targeted searches
    specialized_queries = searcher.create_specialized_queries(args.pipelines)
    all_queries.extend(specialized_queries)
    print(f"Specialized approach queries: {len(specialized_queries)}")
    
    # 4. Combined mega searches
    combined_queries = searcher.create_combined_mega_queries(args.pipelines)
    all_queries.extend(combined_queries)
    print(f"Combined mega queries: {len(combined_queries)}")
    
    print(f"\nTotal queries generated: {len(all_queries)}")
    
    # Save comparison results
    summary = searcher.save_comparison_results(all_queries)
    
    print(f"\nComparison Results:")
    print(f"- Total approaches: {len(summary['approaches_compared'])}")
    for approach in summary['approaches_compared']:
        stats = summary['approach_statistics'][approach]
        print(f"  - {approach}: {stats['query_count']} queries, {stats['category_count']} categories")
    
    print(f"\nFiles generated:")
    print(f"- all_search_queries_comparison.jsonl (detailed queries)")
    print(f"- search_approach_comparison.json (summary statistics)")
    print(f"- search_queries_comparison.csv (analysis format)")
    
    print(f"\nNext step: Execute these queries with web_search tool to compare results!")
    
    return all_queries

if __name__ == "__main__":
    queries = main()
