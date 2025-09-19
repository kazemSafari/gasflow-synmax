#!/usr/bin/env python3
"""
Canonical News Search

Find related news for each unique canonical pipeline entity using free providers.

Design goals:
- Use canonical dataset under data_transformed/ (post-ER) only
- Build concise queries from canonical entity + light context (connecting entity, location, state)
- Search multiple free providers (DDG News, Google News RSS, optional GNews)
- Parallelize searches (I/O bound) with bounded concurrency
- Log each attempt succinctly: provider, query preview, result count (FOUND/NONE)
- Produce lean outputs per entity (<= 20 items), plus a compact index CSV

Outputs:
- results/news_search/canonical_entities/<entity_slug>/news.jsonl
- results/news_search/canonical_entities/index.csv

Configuration:
- config/news_search.yml (defaults, providers, limits). CLI args override.

Usage:
    python -m src.news_search.canonical_news_search \
        --since 2022-01-01 --max-workers 16 --limit-entities 0 --max-per-query 6
"""

from __future__ import annotations

import argparse
import concurrent.futures
import threading
import dataclasses
import json
import math
import os
import re
import sys
from collections import defaultdict, Counter
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import pandas as pd
import polars as pl
import yaml

# Strict policy: hard-import providers; fail immediately if missing
from duckduckgo_search import DDGS  # type: ignore
import feedparser  # type: ignore
from gnews import GNews  # type: ignore

from src.utils.paths import news_search_output_dir, get_canonical_data_file, config_dir


# ---------------------------- Config & constants ---------------------------- #


DEFAULT_CONFIG: Dict[str, Any] = {
    "since": "2022-01-01",
    "providers": ["ddg", "gnrss", "gnews"],
    "max_workers": 16,
    "max_per_query": 6,
    "max_per_entity": 20,
    "query_variants_per_entity": 4,
    "top_k_context": {
        "er_connecting_entity_canonical": 2,
        "er_loc_name_canonical": 2,
        "state": 1
    },
    "recent_months": 3,  # add recent rolling window query if positive
    "keywords": {
        "operational_failures": ["shutdown", "outage", "curtailment", "force majeure"],
        "physical_incidents": ["leak", "rupture", "explosion", "fire"],
        "regulatory": ["PHMSA", "FERC", "order", "violation"],
        "environmental": ["spill", "contamination", "methane release"],
    },
    "cache": {
        "enabled": True,
        "path": str(news_search_output_dir() / "cache" / "url_cache.json"),
    },
    "expanded_yaml_path": str(config_dir() / "gas_incident_keywords_expanded.yml"),
    "expanded_terms_per_query": 3,
    "expanded_context_terms_max": 2,
    "max_context_tokens": 1,
    "query_variant_unquoted": True,
    "query_variant_alias_strip_pipeline_suffix": True,
    "use_connecting_as_base": True,
}


def load_config(path: Optional[str]) -> Dict[str, Any]:
    cfg = DEFAULT_CONFIG.copy()
    try:
        cfg_path = Path(path) if path else (config_dir() / "news_search.yml")
        if cfg_path.exists():
            with open(cfg_path, "r", encoding="utf-8") as f:
                file_cfg = yaml.safe_load(f) or {}
            # shallow merge
            for k, v in file_cfg.items():
                cfg[k] = v
    except Exception as e:
        print(f"Config load failed, using defaults: {e}")
    return cfg


# ----------------------------- Provider adapters --------------------------- #


def _safe_dt_str(dt: Any) -> str:
    try:
        if isinstance(dt, str):
            return dt
        return datetime.fromtimestamp(dt).isoformat()
    except Exception:
        return ""


class Provider:
    name: str = "provider"

    def search(self, query: str, limit: int) -> List[Dict[str, Any]]:
        raise NotImplementedError


class DDGProvider(Provider):
    name = "ddg"

    def __init__(self) -> None:
        pass

    def search(self, query: str, limit: int) -> List[Dict[str, Any]]:
        # Retry a few times on transient rate limits, then raise
        from time import sleep
        import random
        # Global simple rate-limit: allow only a few concurrent DDG calls
        global _DDG_SEM
        if '_DDG_SEM' not in globals():
            _DDG_SEM = threading.BoundedSemaphore(value=2)
        attempts = 0
        last_err: Exception | None = None
        while attempts < 3:
            try:
                with _DDG_SEM:
                    with DDGS() as ddgs:  # type: ignore
                        rows = list(ddgs.news(query, max_results=limit))
                        sleep(0.4)
                break
            except Exception as e:  # keep strict: re-raise after limited retries
                last_err = e
                attempts += 1
                if attempts >= 3:
                    raise
                sleep(1.0 + random.random() * 1.5)
        out: List[Dict[str, Any]] = []
        for r in rows:
            out.append({
                "title": r.get("title"),
                "url": r.get("url") or r.get("link"),
                "source": r.get("source"),
                "published": r.get("date") or r.get("published"),
                "provider": self.name,
            })
        return out


class DDGTextProvider(Provider):
    name = "ddg_text"

    def __init__(self) -> None:
        pass

    def search(self, query: str, limit: int) -> List[Dict[str, Any]]:
        from time import sleep
        import random
        global _DDG_SEM
        if '_DDG_SEM' not in globals():
            _DDG_SEM = threading.BoundedSemaphore(value=2)
        attempts = 0
        while attempts < 3:
            try:
                with _DDG_SEM:
                    with DDGS() as ddgs:  # type: ignore
                        rows = list(ddgs.text(query, max_results=limit))
                        sleep(0.4)
                break
            except Exception:
                attempts += 1
                if attempts >= 3:
                    raise
                sleep(1.0 + random.random() * 1.5)
        out: List[Dict[str, Any]] = []
        for r in rows:
            out.append({
                "title": r.get("title"),
                "url": r.get("href") or r.get("url"),
                "source": r.get("source") or r.get("body"),
                "published": r.get("date"),
                "provider": self.name,
            })
        return out


class GoogleNewsRSSProvider(Provider):
    name = "gnrss"

    def __init__(self) -> None:
        pass

    @staticmethod
    def _build_url(query: str) -> str:
        # Use Google News RSS with encoded query
        import urllib.parse as _up
        q = _up.quote(query)
        return f"https://news.google.com/rss/search?q={q}&hl=en-US&gl=US&ceid=US:en"

    def search(self, query: str, limit: int) -> List[Dict[str, Any]]:
        url = self._build_url(query)
        feed = feedparser.parse(url)  # type: ignore
        out: List[Dict[str, Any]] = []
        for entry in feed.entries[: max(0, limit)]:
            out.append({
                "title": getattr(entry, "title", None),
                "url": getattr(entry, "link", None),
                "source": getattr(entry, "source", {}).get("title") if hasattr(entry, "source") else None,
                "published": getattr(entry, "published", None),
                "provider": self.name,
            })
        return out


class GNewsProvider(Provider):
    name = "gnews"

    def __init__(self) -> None:
        self.client = GNews(language='en', country='US', max_results=100)

    def search(self, query: str, limit: int) -> List[Dict[str, Any]]:
        # gnews API: get_news(query)
        rows = self.client.get_news(query)[: max(0, limit)]
        out: List[Dict[str, Any]] = []
        for r in rows:
            out.append({
                "title": r.get("title"),
                "url": r.get("url") or r.get("link"),
                "source": (r.get("publisher") or {}).get("title") if isinstance(r.get("publisher"), dict) else None,
                "published": r.get("published date"),
                "provider": self.name,
            })
        return out


def get_providers(names: Sequence[str]) -> List[Provider]:
    name_to_cls = {"ddg": DDGProvider, "gnrss": GoogleNewsRSSProvider, "gnews": GNewsProvider, "ddg_text": DDGTextProvider}
    providers: List[Provider] = []
    for n in names:
        cls = name_to_cls.get(n)
        if not cls:
            continue
        p = cls()
        providers.append(p)
    # DDG first per request (Cursor built-in-like)
    providers.sort(key=lambda p: 0 if p.name == "ddg" else (1 if p.name == "gnrss" else (2 if p.name == "gnews" else 3)))
    return providers


# ----------------------------- Query generation ---------------------------- #


def slugify(value: str) -> str:
    value = value.strip().lower()
    value = re.sub(r"[^a-z0-9]+", "-", value)
    value = value.strip("-")
    return value[:80] if value else "entity"


def _flatten_yaml_terms(d: Any) -> List[str]:
    terms: List[str] = []
    if isinstance(d, list):
        for x in d:
            if isinstance(x, str):
                terms.append(x)
    elif isinstance(d, dict):
        for _, v in d.items():
            terms.extend(_flatten_yaml_terms(v))
    return terms


_CORP_SUFFIXES = [
    "incorporated", "inc.", "inc", "l.l.c.", "llc", "l.p.", "lp", "ltd.", "ltd", "corp.", "corp", "co.", "co", "company",
    "pipeline company", "pipeline co.", "pipeline co", "partners", "holdings", "systems", "system"
]


def _normalize_entity_text(name: str) -> str:
    s = name.lower().strip()
    s = re.sub(r"[,()]+", " ", s)
    for suf in _CORP_SUFFIXES:
        s = re.sub(rf"\b{suf}\b", " ", s)
    s = re.sub(r"\s+", " ", s).strip()
    return s


def _is_clean_context_token(token: str) -> bool:
    t = token.strip()
    if not t:
        return False
    if any(ch.isdigit() for ch in t):
        return False
    if any(c in t for c in ["/", "\\", ",", ".", ":", ";", "(", ")"]):
        return False
    # Only letters, spaces, and hyphens
    return bool(re.match(r"^[A-Za-z][A-Za-z\s\-]{1,40}$", t))


def _strip_pipeline_suffixes(name: str) -> str:
    s = name
    for suf in [" pipeline", " transmission", " company", " co", " co.", " corp", " corp."]:
        s = re.sub(rf"\b{suf}\b", "", s).strip()
    return re.sub(r"\s+", " ", s)


@dataclasses.dataclass
class EntityContext:
    canonical_name: str
    connecting_entities: List[str]
    locations: List[str]
    states: List[str]


def select_top_context(series: pl.Series, k: int) -> List[str]:
    if k <= 0:
        return []
    values = [str(x) for x in series.drop_nulls().to_list() if str(x).strip()]
    if not values:
        return []
    c = Counter(values)
    return [t for t, _ in c.most_common(k)]


def load_entities_and_context(canonical_path: Path, top_k: Dict[str, int]) -> Tuple[List[str], Dict[str, EntityContext]]:
    # Determine available columns
    scan = pl.scan_parquet(str(canonical_path))
    cols = scan.columns

    # Required canonical entity column
    entity_col = "er_pipeline_name_canonical" if "er_pipeline_name_canonical" in cols else ("pipeline_name" if "pipeline_name" in cols else None)
    if not entity_col:
        raise RuntimeError("Canonical pipeline column not found (er_pipeline_name_canonical/pipeline_name)")

    # Optional context columns (prefer canonical versions)
    conn_entity_col = "er_connecting_entity_canonical" if "er_connecting_entity_canonical" in cols else ("connecting_entity" if "connecting_entity" in cols else None)
    loc_col = "er_loc_name_canonical" if "er_loc_name_canonical" in cols else ("loc_name" if "loc_name" in cols else None)
    # State must be present per policy (accept 'state' or 'state_abb')
    state_col = "state" if "state" in cols else ("state_abb" if "state_abb" in cols else None)
    if state_col is None:
        raise RuntimeError("Required state column not found ('state' or 'state_abb') in canonical dataset")

    # Collect unique canonical entities
    entities_df = scan.select(pl.col(entity_col)).unique().drop_nulls().collect()
    entities = [str(x) for x in entities_df[entity_col].to_list() if str(x).strip()]

    # For context, group by canonical entity to compute top-K tokens
    needed_cols = [entity_col]
    if conn_entity_col:
        needed_cols.append(conn_entity_col)
    if loc_col:
        needed_cols.append(loc_col)
    if state_col:
        needed_cols.append(state_col)

    ctx_df = pl.scan_parquet(str(canonical_path)).select([pl.col(c) for c in needed_cols]).collect()

    contexts: Dict[str, EntityContext] = {}
    k_conn = int(top_k.get(conn_entity_col or "", 0)) if conn_entity_col else 0
    k_loc = int(top_k.get(loc_col or "", 0)) if loc_col else 0
    k_state = int(top_k.get("state", 0)) if state_col else 0

    # Build context per entity
    for name, subdf in ctx_df.group_by(entity_col):
        ent = name[0] if isinstance(name, tuple) else name
        if not isinstance(subdf, pl.DataFrame):
            subdf = pl.DataFrame(subdf)
        conn_list = select_top_context(subdf[conn_entity_col], k_conn) if conn_entity_col else []
        loc_list = select_top_context(subdf[loc_col], k_loc) if loc_col else []
        state_list = select_top_context(subdf[state_col], k_state) if state_col else []
        contexts[str(ent)] = EntityContext(
            canonical_name=str(ent),
            connecting_entities=conn_list,
            locations=loc_list,
            states=state_list,
        )

    print(f"Canonical column: {entity_col} | Context columns present: "
          f"connecting_entity={bool(conn_entity_col)}, loc={bool(loc_col)}, state=True")
    return entities, contexts


def build_query_variants(entity: EntityContext, since: str, keywords_cfg: Dict[str, List[str]], recent_months: int, expanded_yaml_path: Optional[str] = None, expanded_terms_per_query: int = 3, expanded_context_terms_max: int = 2, max_context_tokens: int = 1, query_variant_unquoted: bool = True, query_variant_alias_strip_pipeline_suffix: bool = True, use_connecting_as_base: bool = True) -> Dict[str, List[str]]:
    queries_hist: List[str] = []
    queries_recent: List[str] = []
    base_name = _normalize_entity_text(entity.canonical_name)
    base = f'"{base_name}"'
    years_seg = "(2022 OR 2023 OR 2024 OR 2025)"

    # Choose one keyword from each category to keep queries short and diverse
    picks: List[str] = []
    for cat in ["physical_incidents", "operational_failures", "regulatory", "environmental"]:
        terms = keywords_cfg.get(cat, [])
        if terms:
            picks.append(terms[0])

    # Context tokens
    ctx_tokens: List[str] = []
    if entity.connecting_entities:
        ce = _normalize_entity_text(entity.connecting_entities[0])
        if _is_clean_context_token(ce):
            ctx_tokens.append(ce)
    # Prefer location; else state (avoid mixing geographies in one query)
    if entity.locations:
        loc = _normalize_entity_text(entity.locations[0])
        if _is_clean_context_token(loc):
            ctx_tokens.append(loc)
    elif entity.states:
        st = str(entity.states[0])
        if _is_clean_context_token(st):
            ctx_tokens.append(st)
    # filter out low-signal placeholders
    bad = {"none", "null", "nan", "n/a"}
    ctx_tokens = [t for t in ctx_tokens if str(t).strip() and str(t).strip().lower() not in bad]
    # de-duplicate
    seen_ctx: set[str] = set()
    de_ctx: List[str] = []
    for t in ctx_tokens:
        ts = str(t).strip()
        if ts not in seen_ctx:
            de_ctx.append(ts)
            seen_ctx.add(ts)
    ctx_tokens = de_ctx

    if max_context_tokens > 0 and len(ctx_tokens) > max_context_tokens:
        ctx_tokens = ctx_tokens[:max_context_tokens]
    ctx = " ".join(ctx_tokens) if ctx_tokens else "pipeline"

    for kw in picks:
        queries_hist.append(f"{base} {kw} {ctx} {years_seg}")
        if query_variant_unquoted:
            queries_hist.append(f"{base_name} {kw} {ctx} {years_seg}")
        if query_variant_alias_strip_pipeline_suffix:
            alias_base = _strip_pipeline_suffixes(base_name)
            if alias_base != base_name:
                queries_hist.append(f'"{alias_base}" {kw} {ctx} {years_seg}')

    # Recent rolling window set
    if recent_months and recent_months > 0:
        recent_since = (datetime.utcnow() - timedelta(days=recent_months * 30)).date().isoformat()
        for kw in picks:
            queries_recent.append(f"{base} {kw} {ctx} (2024 OR 2025)")
            if query_variant_unquoted:
                queries_recent.append(f"{base_name} {kw} {ctx} (2024 OR 2025)")
            if query_variant_alias_strip_pipeline_suffix:
                alias_base = _strip_pipeline_suffixes(base_name)
                if alias_base != base_name:
                    queries_recent.append(f'"{alias_base}" {kw} {ctx} (2024 OR 2025)')

    # Expanded YAML-driven terms to broaden coverage
    if expanded_yaml_path:
        ypath = Path(expanded_yaml_path)
        if not ypath.exists():
            raise RuntimeError(f"Expanded keywords YAML not found: {ypath}")
        with open(ypath, "r", encoding="utf-8") as f:
            ycfg = yaml.safe_load(f) or {}
        domains = (ycfg or {}).get("domains", {})
        context_terms = (ycfg or {}).get("context_terms", [])[:expanded_context_terms_max]
        # flatten a moderate set of high-signal words
        expanded_terms = _flatten_yaml_terms(domains)[: max(1, expanded_terms_per_query * 6)]
        # create a few composite queries mixing multiple expanded terms
        et_chunks: List[List[str]] = []
        for i in range(0, len(expanded_terms), max(1, expanded_terms_per_query)):
            et_chunks.append(expanded_terms[i:i + expanded_terms_per_query])
        # build historical variants
        for chunk in et_chunks[:3]:
            q = f"{base} {' '.join(chunk)} {' '.join(context_terms)} {ctx} {years_seg}"
            queries_hist.append(q)
        # build recent variants
        if recent_months and recent_months > 0:
            for chunk in et_chunks[:2]:
                q = f"{base} {' '.join(chunk)} {' '.join(context_terms)} {ctx} (2024 OR 2025)"
                queries_recent.append(q)

    # Optional: use connecting pipeline/entity as base
    if use_connecting_as_base:
        alt_bases: List[str] = []
        if entity.connecting_entities:
            alt_bases.append(_normalize_entity_text(entity.connecting_entities[0]))
        # Treat location occasionally as base too
        if entity.locations:
            alt_bases.append(_normalize_entity_text(entity.locations[0]))
        for ab in alt_bases:
            if not _is_clean_context_token(ab):
                continue
            abq = f'"{ab}"'
            for kw in picks:
                queries_hist.append(f"{abq} {kw} {years_seg}")
                if query_variant_unquoted:
                    queries_hist.append(f"{ab} {kw} {years_seg}")
    # Uniq
    def _uniq(xs: List[str]) -> List[str]:
        out: List[str] = []
        seen: set[str] = set()
        for q in xs:
            if q not in seen:
                out.append(q)
                seen.add(q)
        return out
    return {"historical": _uniq(queries_hist), "recent": _uniq(queries_recent)}


# ------------------------------- Orchestration ----------------------------- #


def dedupe_results(rows: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    seen = set()
    out: List[Dict[str, Any]] = []
    for r in rows:
        url = r.get("url")
        if not url or url in seen:
            continue
        seen.add(url)
        out.append(r)
    return out


def _parse_published_date(val: Any) -> Optional[datetime]:
    if not val:
        return None
    # try common formats
    try:
        return datetime.fromisoformat(str(val).replace("Z", "+00:00"))
    except Exception:
        pass
    for fmt in ["%a, %d %b %Y %H:%M:%S %Z", "%Y-%m-%d %H:%M:%S", "%Y-%m-%d"]:
        try:
            return datetime.strptime(str(val), fmt)
        except Exception:
            continue
    return None


def _extract_date_from_url(url: Optional[str]) -> Optional[datetime]:
    if not url:
        return None
    try:
        m = re.search(r"/(20\d{2})/(\d{1,2})/(\d{1,2})(/|\b)", url)
        if m:
            y, mo, d = int(m.group(1)), int(m.group(2)), int(m.group(3))
            return datetime(y, mo, d)
        m2 = re.search(r"(20\d{2})-(\d{2})-(\d{2})", url)
        if m2:
            y, mo, d = int(m2.group(1)), int(m2.group(2)), int(m2.group(3))
            return datetime(y, mo, d)
    except Exception:
        return None
    return None


def search_one(provider: Provider, query: str, limit: int) -> Tuple[str, str, List[Dict[str, Any]]]:
    try:
        rows = provider.search(query, limit)
        count = len(rows)
        if count:
            print(f"[{provider.name}] {query[:90]} -> FOUND {count}")
        else:
            print(f"[{provider.name}] {query[:90]} -> NONE")
        return provider.name, query, rows
    except Exception as e:
        # Strict policy: raise, do not fallback
        raise


def write_entity_results(base_out: Path, entity_slug: str, rows: List[Dict[str, Any]]) -> Optional[Path]:
    if not rows:
        return None
    ent_dir = base_out / "canonical_entities" / entity_slug
    ent_dir.mkdir(parents=True, exist_ok=True)
    # Normalize published date fields (add published_date, published_ymd)
    norm_rows: List[Dict[str, Any]] = []
    for r in rows:
        pdv = _parse_published_date(r.get("published")) or _extract_date_from_url(r.get("url"))
        if pdv:
            r["published_date"] = pdv.isoformat()
            r["published_ymd"] = pdv.date().isoformat()
        else:
            r["published_date"] = None
            r["published_ymd"] = None
        norm_rows.append(r)

    # JSONL (full fidelity)
    out_file = ent_dir / "news.jsonl"
    with open(out_file, "w", encoding="utf-8") as f:
        for r in norm_rows:
            f.write(json.dumps(r) + "\n")
    # CSV (human-readable)
    try:
        pd.DataFrame(norm_rows)[["title", "url", "source", "published_ymd", "published_date", "provider", "entity"]].to_csv(
            ent_dir / "news.csv", index=False
        )
    except Exception:
        # best-effort; JSONL is canonical
        pass
    return out_file


def load_url_cache(cache_path: Path) -> Dict[str, bool]:
    if not cache_path.exists():
        return {}
    try:
        with open(cache_path, "r", encoding="utf-8") as f:
            data = json.load(f)
        if isinstance(data, dict):
            return {str(k): bool(v) for k, v in data.items()}
        return {}
    except Exception:
        return {}


def save_url_cache(cache_path: Path, cache: Dict[str, bool]) -> None:
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    with open(cache_path, "w", encoding="utf-8") as f:
        json.dump(cache, f)


def main() -> int:
    ap = argparse.ArgumentParser(description="Canonical news search for pipeline entities")
    ap.add_argument("--config", default=None, help="Path to config/news_search.yml")
    ap.add_argument("--since", default=None, help="Override since date (YYYY-MM-DD)")
    ap.add_argument("--providers", default=None, help="Comma-separated providers (ddg,gnrss,gnews)")
    ap.add_argument("--max-workers", type=int, default=None)
    ap.add_argument("--max-per-query", type=int, default=None)
    ap.add_argument("--max-per-entity", type=int, default=None)
    ap.add_argument("--limit-entities", type=int, default=0, help="If >0, limit number of entities for this run")
    ap.add_argument("--dry-run", action="store_true", help="Do not write files, just print counts")
    args = ap.parse_args()

    cfg = load_config(args.config)
    if args.since:
        cfg["since"] = args.since
    if args.providers:
        cfg["providers"] = [p.strip() for p in args.providers.split(",") if p.strip()]
    if args.max_workers is not None:
        cfg["max_workers"] = args.max_workers
    if args.max_per_query is not None:
        cfg["max_per_query"] = args.max_per_query
    if args.max_per_entity is not None:
        cfg["max_per_entity"] = args.max_per_entity

    base_out = news_search_output_dir()
    canonical_path = get_canonical_data_file()

    # Load entities & contexts
    entities, contexts = load_entities_and_context(
        canonical_path=canonical_path,
        top_k=cfg.get("top_k_context", {}),
    )

    if args.limit_entities and args.limit_entities > 0:
        entities = entities[: args.limit_entities]

    providers = get_providers(cfg.get("providers", []))

    since = cfg.get("since", "2022-01-01")
    recent_months = int(cfg.get("recent_months", 0) or 0)
    max_per_query = int(cfg.get("max_per_query", 6))
    max_per_entity = int(cfg.get("max_per_entity", 20))
    max_workers = int(cfg.get("max_workers", 16))

    # URL cache
    cache_cfg = cfg.get("cache", {}) or {}
    cache_enabled = bool(cache_cfg.get("enabled", True))
    cache_path = Path(cache_cfg.get("path", str(news_search_output_dir() / "cache" / "url_cache.json")))
    url_cache: Dict[str, bool] = load_url_cache(cache_path) if cache_enabled else {}

    # Global index rows
    index_rows: List[Dict[str, Any]] = []

    print(f"Entities: {len(entities)} | Providers: {[p.name for p in providers]} | since={since} | per_entity_limit={max_per_entity}")

    for i, ent_name in enumerate(entities, 1):
        ctx = contexts.get(ent_name) or EntityContext(ent_name, [], [], [])
        slug = slugify(ent_name)
        # Build concise queries (historical + recent)
        qsets = build_query_variants(
            ctx,
            since=since,
            keywords_cfg=cfg.get("keywords", {}),
            recent_months=recent_months,
            expanded_yaml_path=cfg.get("expanded_yaml_path"),
            expanded_terms_per_query=int(cfg.get("expanded_terms_per_query", 3)),
            expanded_context_terms_max=int(cfg.get("expanded_context_terms_max", 2)),
        )
        # Limit number of variants per set
        q_limit = int(cfg.get("query_variants_per_entity", 4))
        q_hist = qsets["historical"][: q_limit]
        q_recent = qsets["recent"][: q_limit]

        print(f"\n[{i}/{len(entities)}] Entity: {ent_name} | queries_hist={len(q_hist)} | queries_recent={len(q_recent)}")

        tasks: List[Tuple[Provider, str, str]] = []  # (provider, query, set_label)
        for q in q_hist:
            for p in providers:
                tasks.append((p, q, "historical"))
        for q in q_recent:
            for p in providers:
                tasks.append((p, q, "recent"))

        results_all: List[Dict[str, Any]] = []
        with concurrent.futures.ThreadPoolExecutor(max_workers=max_workers) as ex:
            futs = [ex.submit(search_one, p, q, max_per_query) for (p, q, _label) in tasks]
            for fut in concurrent.futures.as_completed(futs):
                _, q_used, rows = fut.result()
                for r in rows:
                    r["query"] = q_used
                    r["entity"] = ent_name
                results_all.extend(rows)

        # Post-filter by publish date >= since if available; fallback to URL date
        try:
            since_dt = datetime.fromisoformat(since)
        except Exception:
            since_dt = None
        if since_dt:
            filtered_rows: List[Dict[str, Any]] = []
            for r in results_all:
                pdv = _parse_published_date(r.get("published")) or _extract_date_from_url(r.get("url"))
                if pdv is None or pdv >= since_dt:
                    filtered_rows.append(r)
            results_all = filtered_rows

        # Global de-duplication by URL and cache
        results_all = dedupe_results(results_all)
        if cache_enabled:
            filtered: List[Dict[str, Any]] = []
            for r in results_all:
                url = r.get("url")
                if not url:
                    continue
                if url_cache.get(url):
                    continue
                url_cache[url] = True
                filtered.append(r)
            results_all = filtered
        if len(results_all) > max_per_entity:
            results_all = results_all[:max_per_entity]

        found = len(results_all)
        print(f"Entity total results: {found}")

        if not args.dry_run:
            out_file_opt = write_entity_results(base_out, slug, results_all)
        else:
            out_file_opt = Path("(dry-run)")

        index_rows.append({
            "entity": ent_name,
            "slug": slug,
            "results": found,
            "output_file": str(out_file_opt) if out_file_opt else "",
        })

    # Write compact index
    if not args.dry_run:
        idx_df = pd.DataFrame(index_rows)
        idx_dir = base_out / "canonical_entities"
        idx_dir.mkdir(parents=True, exist_ok=True)
        idx_file = idx_dir / "index.csv"
        idx_df.to_csv(idx_file, index=False)
        print(f"\nIndex written: {idx_file}")
        if cache_enabled:
            save_url_cache(cache_path, url_cache)

    print("\nDone.")
    return 0


if __name__ == "__main__":
    sys.exit(main())


