#!/usr/bin/env python3
"""
Focused June 2023 Major Pipeline Incident Search

More targeted search for the specific major incident around June 13-16, 2023
that caused sustained gas flow disruption lasting throughout the year.

Focus on major pipeline systems and catastrophic incident types.
"""
import argparse
import json
import time
from datetime import datetime
from pathlib import Path
from typing import List, Dict

from duckduckgo_search import DDGS

def build_targeted_queries() -> List[str]:
    """Build highly targeted queries for major pipeline systems and catastrophic incidents."""
    
    # Major US pipeline systems that could cause nationwide impacts
    major_pipelines = [
        "Transcontinental Gas Pipe Line",
        "Transco",
        "Texas Eastern Transmission",
        "Tennessee Gas Pipeline", 
        "Columbia Gas Transmission",
        "ANR Pipeline",
        "Dominion Energy Transmission",
        "Kinder Morgan",
        "Williams Companies",
        "TC Energy",
        "Enbridge"
    ]
    
    # Catastrophic incident types
    incident_types = [
        "explosion",
        "rupture", 
        "blast",
        "fire",
        "shutdown",
        "outage",
        "emergency",
        "force majeure"
    ]
    
    # Date-specific queries
    date_queries = [
        '"June 13, 2023"',
        '"June 14, 2023"', 
        '"June 15, 2023"',
        '"June 16, 2023"',
        '"June 2023"'
    ]
    
    queries = []
    
    # Pipeline + incident + date combinations
    for pipeline in major_pipelines:
        for incident in incident_types:
            queries.extend([
                f'"{pipeline}" {incident} June 2023',
                f'"{pipeline}" {incident} "June 13" 2023',
                f'"{pipeline}" {incident} "June 14" 2023'
            ])
    
    # Broader searches for major 2023 incidents
    major_incident_queries = [
        '"gas pipeline explosion" "June 2023" United States',
        '"interstate pipeline" explosion "June 2023"',
        '"transmission pipeline" fire "June 2023"', 
        '"gas pipeline" rupture "June 13, 2023"',
        '"gas pipeline" rupture "June 14, 2023"',
        '"pipeline emergency" "June 2023" shutdown',
        '"force majeure" "gas pipeline" "June 2023"',
        'FERC emergency order "gas pipeline" June 2023',
        'PHMSA investigation "gas pipeline" June 2023',
        '"natural gas" supply disruption "June 2023" sustained',
        '"pipeline integrity" failure "June 2023"',
        '"compressor station" explosion "June 2023"',
        '"meter station" incident "June 2023"',
        'Texas gas pipeline incident "June 2023"',
        'Louisiana gas pipeline incident "June 2023"',
        'Oklahoma gas pipeline incident "June 2023"'
    ]
    
    queries.extend(major_incident_queries)
    
    # Known major incidents or company-specific searches
    company_searches = [
        'Kinder Morgan incident "June 2023"',
        'Williams Companies incident "June 2023"',
        'TC Energy incident "June 2023"',
        'Enbridge incident "June 2023"',
        'Enterprise Products incident "June 2023"',
        'Energy Transfer incident "June 2023"'
    ]
    
    queries.extend(company_searches)
    
    return queries

def ddg_search_enhanced(query: str, max_results: int = 15) -> List[Dict]:
    """Enhanced DuckDuckGo search with error handling."""
    try:
        with DDGS() as ddgs:
            results = list(ddgs.news(query, max_results=max_results))
            return results
    except Exception as e:
        print(f"Search failed for query: {query[:50]}... Error: {e}")
        return []

def filter_by_date_relevance(articles: List[Dict]) -> List[Dict]:
    """Filter articles by date relevance to June 2023."""
    relevant_articles = []
    
    for article in articles:
        date_str = str(article.get('date', ''))
        title = article.get('title', '').lower()
        body = article.get('body', '').lower()
        content = f"{title} {body}"
        
        # High priority for June 2023 dates
        if '2023-06' in date_str:
            article['date_relevance'] = 10
            relevant_articles.append(article)
        elif any(term in content for term in ['june 2023', 'june 13', 'june 14', 'june 15', 'june 16']):
            article['date_relevance'] = 8
            relevant_articles.append(article)
        elif '2023' in content:
            article['date_relevance'] = 5
            relevant_articles.append(article)
        elif any(term in content for term in ['june', '2023']):
            article['date_relevance'] = 3
            relevant_articles.append(article)
    
    return sorted(relevant_articles, key=lambda x: x.get('date_relevance', 0), reverse=True)

def main():
    parser = argparse.ArgumentParser(description="Focused search for June 2023 pipeline incident")
    parser.add_argument('--output-dir', default='results/news_search/june_2023_investigation', 
                        help='Output directory')
    parser.add_argument('--max-per-query', type=int, default=10,
                        help='Max results per query')
    
    args = parser.parse_args()
    
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    print("🎯 FOCUSED SEARCH: Major pipeline incident June 13-16, 2023")
    print("=" * 70)
    
    queries = build_targeted_queries()
    print(f"Generated {len(queries)} targeted queries")
    
    all_articles = []
    high_priority_results = []
    
    for i, query in enumerate(queries, 1):
        print(f"[{i}/{len(queries)}] {query[:60]}...", end=' ')
        
        results = ddg_search_enhanced(query, max_results=args.max_per_query)
        
        for result in results:
            result['search_query'] = query
            result['query_priority'] = 1 if any(term in query.lower() 
                                               for term in ['"june 13"', '"june 14"', '"june 15"', '"june 16"']) else 2
        
        all_articles.extend(results)
        print(f"({len(results)})")
        
        # Collect high priority results (specific date searches)
        if any(term in query.lower() for term in ['"june 13"', '"june 14"', '"june 15"', '"june 16"']):
            high_priority_results.extend(results)
        
        time.sleep(0.3)  # Rate limiting
    
    print(f"\nResults Summary:")
    print(f"- Total articles: {len(all_articles)}")
    print(f"- High priority (specific dates): {len(high_priority_results)}")
    
    # Remove duplicates
    seen_urls = set()
    unique_articles = []
    for article in all_articles:
        url = article.get('url', '')
        if url and url not in seen_urls:
            seen_urls.add(url)
            unique_articles.append(article)
    
    # Filter by date relevance  
    date_relevant = filter_by_date_relevance(unique_articles)
    
    print(f"- Unique articles: {len(unique_articles)}")
    print(f"- Date-relevant articles: {len(date_relevant)}")
    
    # Save results
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    
    focused_results = {
        'search_metadata': {
            'timestamp': datetime.now().isoformat(),
            'search_type': 'focused_major_pipeline_incident',
            'target_dates': ['2023-06-13', '2023-06-14', '2023-06-15', '2023-06-16'],
            'focus': 'Major pipeline systems and catastrophic incidents',
            'total_queries': len(queries),
            'total_articles': len(all_articles),
            'unique_articles': len(unique_articles),
            'date_relevant': len(date_relevant)
        },
        'high_priority_results': high_priority_results,
        'date_relevant_articles': date_relevant[:30]  # Top 30
    }
    
    output_file = output_dir / f"focused_june_2023_search_{timestamp}.json"
    with open(output_file, 'w') as f:
        json.dump(focused_results, f, indent=2, default=str)
    
    print(f"\n💾 Results saved to: {output_file}")
    
    # Display top findings
    print(f"\n🔥 TOP DATE-RELEVANT FINDINGS:")
    print("=" * 70)
    
    for i, article in enumerate(date_relevant[:8], 1):
        print(f"\n{i}. {article.get('title', 'No title')}")
        print(f"   Date: {article.get('date', 'Unknown')}")
        print(f"   Source: {article.get('source', 'Unknown')}")
        print(f"   Date Relevance: {article.get('date_relevance', 0)}/10")
        print(f"   URL: {article.get('url', 'No URL')}")
        
        if article.get('body'):
            preview = article['body'][:150] + "..." if len(article.get('body', '')) > 150 else article.get('body', '')
            print(f"   Preview: {preview}")
    
    if not date_relevant:
        print("⚠️  No articles found matching June 2023 timeframe.")
        print("   This could indicate:")
        print("   1. The incident may not have been widely reported")
        print("   2. Different search terms are needed")
        print("   3. The incident may have been classified/restricted")
        print("   4. The date range may be slightly different")
    
    return focused_results

if __name__ == "__main__":
    main()
