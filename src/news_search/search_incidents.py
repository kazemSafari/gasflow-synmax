#!/usr/bin/env python3
"""
DuckDuckGo News Search for Pipeline Incidents.

This module implements a basic news search system using DuckDuckGo's news search API
to find pipeline-related incidents and operational events.

Features:
- DuckDuckGo news search integration
- Configurable keyword-based search queries
- Date range filtering with 'since:' syntax
- URL-based result deduplication
- JSON output with query metadata

Search Strategy:
- Loads keywords from YAML configuration files
- Combines domain terms with context terms and entities
- Uses DuckDuckGo's news search mode for incident discovery
- Simple deduplication based on URL matching

Usage:
    python src/news_search/search_incidents.py --yaml config/gas_incident_keywords.yml
    
    python src/news_search/search_incidents.py --entities "Colonial Pipeline" --pretty

Configuration:
    Uses YAML files with domain terms, context terms, and search parameters.
    Default configuration includes pipeline incident keywords and operators.

Output:
    JSON format with query metadata, result counts, and article details including
    title, URL, source, publication date, and matched query information.
"""
import argparse
import itertools
import json
from datetime import datetime
from typing import List, Dict, Iterable

import yaml
from duckduckgo_search import DDGS  # pip install duckduckgo-search

SINCE = "2022-01-01"

def load_keywords(yaml_path: str) -> Dict:
    """
    Load search keywords and configuration from YAML file.
    
    Args:
        yaml_path: Path to YAML configuration file
        
    Returns:
        Dict containing search configuration with domains, context terms, and parameters
    """
    with open(yaml_path, "r") as f:
        cfg = yaml.safe_load(f)
    return cfg

def build_queries(cfg: Dict, entities: Iterable[str] = ()) -> List[str]:
    """
    Build search queries by combining domain terms with context terms and entities.
    
    Args:
        cfg: Configuration dictionary with domains, context_terms, and since parameters
        entities: Additional entity names to include in search queries
        
    Returns:
        List of formatted search query strings with 'since:' date filtering
    """
    since = cfg.get("since", SINCE)
    base_ctx = cfg.get("context_terms", [])
    # flatten domain terms
    domain_terms = list(itertools.chain.from_iterable(cfg["domains"].values()))
    # Compose queries like: "<term> <context> since:2022-01-01"
    queries = []
    tails = base_ctx + list(entities)
    for t in domain_terms:
        # keep queries concise; ddg ranking is good at broad phrases
        q = f'{t} {" OR ".join(tails)} since:{since}'
        queries.append(q)
    return queries

def ddg_search(query: str, max_results: int = 8) -> List[Dict]:
    """
    Execute DuckDuckGo news search for a single query.
    
    Args:
        query: Search query string with keywords and filters
        max_results: Maximum number of results to return
        
    Returns:
        List of dictionaries containing article title, date, source, and link
    """
    # ddg supports "news" and "text" modes; news is better for incidents
    with DDGS() as ddgs:
        results = list(ddgs.news(query, max_results=max_results))  # title, date, source, link
    return results

def dedupe_by_url(rows: List[Dict]) -> List[Dict]:
    """
    Remove duplicate articles based on URL matching.
    
    Args:
        rows: List of article dictionaries with 'url' or 'link' fields
        
    Returns:
        Deduplicated list of article dictionaries
    """
    seen, out = set(), []
    for r in rows:
        url = r.get("url") or r.get("link")
        if not url or url in seen:
            continue
        seen.add(url)
        out.append(r)
    return out

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--yaml", default="config/gas_incident_keywords.yml")
    ap.add_argument("--limit-per-query", type=int, default=6)
    ap.add_argument("--entities", nargs="*", default=[], help="Optional extra tokens (e.g., operator names)")
    ap.add_argument("--pretty", action="store_true")
    args = ap.parse_args()

    cfg = load_keywords(args.yaml)
    queries = build_queries(cfg, entities=args.entities)
    all_hits = []
    for q in queries:
        try:
            hits = ddg_search(q, max_results=args.limit_per_query)
            for h in hits:
                h["query"] = q
            all_hits.extend(hits)
        except Exception as e:
            # keep going
            all_hits.append({"query": q, "error": str(e)})

    # simple post-process
    all_hits = dedupe_by_url(all_hits)
    payload = {
        "generated_at": datetime.utcnow().isoformat() + "Z",
        "since": cfg.get("since", SINCE),
        "n_queries": len(queries),
        "n_results": len(all_hits),
        "results": all_hits,
    }
    if args.pretty:
        print(json.dumps(payload, indent=2))
    else:
        print(json.dumps(payload))

if __name__ == "__main__":
    main()
