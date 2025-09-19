#!/usr/bin/env python3
"""
June 2023 Gas Flow Incident Investigation

Search for major gas pipeline incidents around June 13-16, 2023 that caused
significant flow disruptions lasting throughout the year.

This was described as a "very huge sharp drop in gas flow which stayed low 
for the entire year" and should be a "very famous" incident.

Usage:
    python src/news_search/june_2023_incident_search.py
"""
import argparse
import json
import os
import sys
from datetime import datetime, timedelta
from pathlib import Path
from typing import List, Dict, Any
import time

import yaml
from duckduckgo_search import DDGS

# Add repo root to path for imports
repo_root = Path(__file__).parent.parent.parent
sys.path.insert(0, str(repo_root))

def load_incident_keywords(yaml_path: str) -> Dict[str, Any]:
    """Load gas incident keywords from YAML configuration."""
    with open(yaml_path, "r") as f:
        return yaml.safe_load(f)

def build_focused_queries() -> List[str]:
    """
    Build focused search queries for major pipeline incidents in June 2023.
    
    Based on the description of a "very huge sharp drop" that "stayed low for the entire year",
    this is likely a major explosion, rupture, or catastrophic failure.
    """
    
    # Major incident terms for catastrophic failures
    major_incident_terms = [
        "gas pipeline explosion",
        "natural gas pipeline rupture", 
        "pipeline burst",
        "gas pipeline fire",
        "pipeline blast",
        "gas pipeline accident",
        "gas transmission outage",
        "pipeline emergency shutdown",
        "gas supply disruption"
    ]
    
    # Time-focused queries for June 13-16, 2023
    base_queries = []
    for term in major_incident_terms:
        # Specific date range queries
        base_queries.extend([
            f'{term} June 2023',
            f'{term} "June 13" 2023',
            f'{term} "June 14" 2023', 
            f'{term} "June 15" 2023',
            f'{term} "June 16" 2023',
            f'{term} since:2023-06-10 before:2023-06-20'
        ])
    
    # Add broader context queries for major 2023 incidents
    context_queries = [
        "major gas pipeline incident 2023",
        "natural gas disruption June 2023",
        "pipeline explosion United States June 2023",
        "gas supply emergency 2023",
        "interstate pipeline outage June 2023"
    ]
    
    base_queries.extend(context_queries)
    
    return base_queries

def ddg_search_with_retry(query: str, max_results: int = 10, max_retries: int = 3) -> List[Dict]:
    """Execute DuckDuckGo news search with retry logic."""
    for attempt in range(max_retries):
        try:
            with DDGS() as ddgs:
                results = list(ddgs.news(query, max_results=max_results))
                return results
        except Exception as e:
            if attempt == max_retries - 1:
                print(f"Failed to search after {max_retries} attempts for query: {query}")
                print(f"Error: {e}")
                return []
            time.sleep(2 ** attempt)  # Exponential backoff
    return []

def dedupe_by_url(articles: List[Dict]) -> List[Dict]:
    """Remove duplicate articles based on URL."""
    seen_urls = set()
    unique_articles = []
    
    for article in articles:
        url = article.get('url') or article.get('link', '')
        if url and url not in seen_urls:
            seen_urls.add(url)
            unique_articles.append(article)
    
    return unique_articles

def filter_by_relevance(articles: List[Dict], keywords: List[str]) -> List[Dict]:
    """Filter articles by relevance to major pipeline incidents."""
    relevance_keywords = [
        'explosion', 'blast', 'fire', 'rupture', 'burst', 'leak',
        'emergency', 'shutdown', 'outage', 'disruption', 'accident',
        'pipeline', 'gas', 'natural gas', 'transmission', 'interstate',
        'evacuation', 'fatality', 'injury', 'damage'
    ]
    
    relevant_articles = []
    for article in articles:
        title = article.get('title', '').lower()
        body = article.get('body', '').lower()
        content = f"{title} {body}"
        
        # Score based on keyword matches
        score = sum(1 for keyword in relevance_keywords if keyword in content)
        
        # Prioritize articles mentioning June 2023 or specific dates
        if any(date_term in content for date_term in ['june 2023', 'june 13', 'june 14', 'june 15', 'june 16']):
            score += 5
            
        # High priority for major incident terms
        if any(term in content for term in ['explosion', 'blast', 'rupture', 'emergency']):
            score += 3
            
        if score >= 2:  # Minimum relevance threshold
            article['relevance_score'] = score
            relevant_articles.append(article)
    
    # Sort by relevance score
    return sorted(relevant_articles, key=lambda x: x.get('relevance_score', 0), reverse=True)

def main():
    parser = argparse.ArgumentParser(description="Search for June 2023 gas pipeline incident")
    parser.add_argument('--output-dir', default='results/news_search/june_2023_investigation', 
                        help='Output directory for results')
    parser.add_argument('--max-per-query', type=int, default=15,
                        help='Maximum results per query')
    parser.add_argument('--verbose', action='store_true',
                        help='Verbose logging')
    
    args = parser.parse_args()
    
    # Ensure output directory exists
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    print("🔍 Searching for major gas pipeline incident around June 13-16, 2023...")
    print("=" * 60)
    
    # Build search queries
    queries = build_focused_queries()
    print(f"Generated {len(queries)} search queries")
    
    all_articles = []
    query_results = {}
    
    for i, query in enumerate(queries, 1):
        if args.verbose:
            print(f"[{i}/{len(queries)}] Searching: {query}")
        else:
            print(f"[{i}/{len(queries)}] Searching...", end=' ')
            
        results = ddg_search_with_retry(query, max_results=args.max_per_query)
        query_results[query] = len(results)
        
        # Add query metadata to each result
        for result in results:
            result['search_query'] = query
            result['query_index'] = i
            
        all_articles.extend(results)
        print(f"({len(results)} results)")
        
        # Small delay to be respectful
        time.sleep(0.5)
    
    print(f"\n📊 Search Summary:")
    print(f"Total queries executed: {len(queries)}")
    print(f"Total articles found: {len(all_articles)}")
    
    # Deduplicate articles
    unique_articles = dedupe_by_url(all_articles)
    print(f"Unique articles after deduplication: {len(unique_articles)}")
    
    # Filter by relevance
    relevant_articles = filter_by_relevance(unique_articles, [])
    print(f"Relevant articles after filtering: {len(relevant_articles)}")
    
    # Save results
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    
    # Save all results
    results_summary = {
        'search_metadata': {
            'timestamp': datetime.now().isoformat(),
            'focus_dates': ['2023-06-13', '2023-06-14', '2023-06-15', '2023-06-16'],
            'description': 'Search for major gas pipeline incident causing sustained flow disruption',
            'total_queries': len(queries),
            'total_articles': len(all_articles),
            'unique_articles': len(unique_articles),
            'relevant_articles': len(relevant_articles)
        },
        'query_performance': query_results,
        'articles': relevant_articles[:50]  # Top 50 most relevant
    }
    
    # Save comprehensive results
    results_file = output_dir / f"june_2023_incident_search_{timestamp}.json"
    with open(results_file, 'w') as f:
        json.dump(results_summary, f, indent=2, default=str)
    
    # Save top articles separately for easy review
    top_articles_file = output_dir / f"top_incidents_{timestamp}.json" 
    with open(top_articles_file, 'w') as f:
        json.dump({
            'search_focus': 'Major gas pipeline incident June 13-16, 2023',
            'top_articles': relevant_articles[:10],
            'search_timestamp': datetime.now().isoformat()
        }, f, indent=2, default=str)
    
    print(f"\n💾 Results saved to:")
    print(f"  - Full results: {results_file}")
    print(f"  - Top articles: {top_articles_file}")
    
    # Display top findings
    print(f"\n🔥 TOP FINDINGS:")
    print("=" * 60)
    
    for i, article in enumerate(relevant_articles[:5], 1):
        print(f"\n{i}. {article.get('title', 'No title')}")
        print(f"   Source: {article.get('source', 'Unknown')}")
        print(f"   Date: {article.get('date', 'Unknown')}")
        print(f"   Relevance Score: {article.get('relevance_score', 0)}")
        print(f"   URL: {article.get('url', article.get('link', 'No URL'))}")
        if article.get('body'):
            body = article['body'][:200] + "..." if len(article.get('body', '')) > 200 else article.get('body', '')
            print(f"   Summary: {body}")
    
    print(f"\n✅ Investigation complete. Check {output_dir} for detailed results.")
    
    return results_summary

if __name__ == "__main__":
    main()
