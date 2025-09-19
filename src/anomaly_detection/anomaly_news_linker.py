#!/usr/bin/env python3


import sys
import os
import json
from pathlib import Path
from datetime import datetime, timedelta
from typing import List, Dict, Any
from utils.paths import get_repo_root, anomaly_detection_output_dir, src_dir, news_search_output_dir

import pandas as pd
import argparse

# Env setup
REPO_ROOT = get_repo_root()
OUT_DIR = anomaly_detection_output_dir() / "news-linker"
OUT_DIR.mkdir(parents=True, exist_ok=True)

# Load api_keys.env if present without printing keys
secret_file = REPO_ROOT / "api_keys.env"
if secret_file.exists():
    try:
        for line in secret_file.read_text().splitlines():
            if not line.strip() or line.strip().startswith("#"):
                continue
            k, v = line.split("=", 1)
            os.environ.setdefault(k.strip(), v.strip())
    except Exception:
        pass


def date_str(d: datetime) -> str:
    return d.strftime("%Y-%m-%d")


def get_search_backend():
    if os.getenv("TAVILY_API_KEY"):
        return "tavily"
    if os.getenv("NEWSAPI_KEY"):
        return "newsapi"
    if os.getenv("SERPAPI_KEY"):
        return "serpapi"
    # GDELT requires no key; designate as fallback backend
    return "gdelt"


def search_news(query: str, start: datetime, end: datetime, mode: str) -> List[Dict[str, Any]]:
    if mode == "stub" or os.getenv("NEWS_STUB") == "1":
        # Optional: load local fixtures if present, else empty list
        fixtures = REPO_ROOT / "tools" / "news_stub_db.jsonl"
        results: List[Dict[str, Any]] = []
        if fixtures.exists():
            try:
                with fixtures.open("r", encoding="utf-8") as f:
                    for line in f:
                        try:
                            rec = json.loads(line)
                            # naive filter: date window match only
                            pub = rec.get("published_at") or rec.get("date")
                            if pub:
                                d = str(pub)[:10]
                                if date_str(start) <= d <= date_str(end):
                                    results.append({
                                        "title": rec.get("title"),
                                        "url": rec.get("url"),
                                        "source": rec.get("source"),
                                        "published_at": rec.get("published_at") or rec.get("date"),
                                        "snippet": rec.get("snippet") or rec.get("description"),
                                    })
                        except Exception:
                            continue
            except Exception:
                pass
        return results

    backend = get_search_backend()
    results: List[Dict[str, Any]] = []
    # backend will be one of tavily|newsapi|serpapi|gdelt

    try:
        if backend == "tavily":
            import requests
            url = "https://api.tavily.com/search"
            payload = {
                "api_key": os.environ["TAVILY_API_KEY"],
                "query": query,
                "search_depth": "advanced",
                "include_domains": [],
                "start_published_date": date_str(start),
                "end_published_date": date_str(end),
                "max_results": 8,
            }
            resp = requests.post(url, json=payload, timeout=20)
            resp.raise_for_status()
            data = resp.json()
            for item in data.get("results", []) or []:
                results.append({
                    "title": item.get("title"),
                    "url": item.get("url"),
                    "source": item.get("source"),
                    "published_at": item.get("published_time"),
                    "snippet": item.get("content"),
                })
        elif backend == "newsapi":
            import requests
            url = "https://newsapi.org/v2/everything"
            params = {
                "q": query,
                "from": date_str(start),
                "to": date_str(end),
                "sortBy": "relevancy",
                "language": "en",
                "pageSize": 8,
                "apiKey": os.environ["NEWSAPI_KEY"],
            }
            resp = requests.get(url, params=params, timeout=20)
            resp.raise_for_status()
            data = resp.json()
            for a in data.get("articles", []) or []:
                results.append({
                    "title": a.get("title"),
                    "url": a.get("url"),
                    "source": (a.get("source") or {}).get("name"),
                    "published_at": a.get("publishedAt"),
                    "snippet": a.get("description"),
                })
        elif backend == "serpapi":
            from datetime import timezone
            import requests
            url = "https://serpapi.com/search.json"
            params = {
                "engine": "google_news",
                "q": query,
                "api_key": os.environ["SERPAPI_KEY"],
                "hl": "en",
                "gl": "us",
                "num": 10,
                "tbs": f"cdr:1,cd_min:{date_str(start)},cd_max:{date_str(end)}",
            }
            resp = requests.get(url, params=params, timeout=20)
            resp.raise_for_status()
            data = resp.json()
            for a in data.get("news_results", []) or []:
                results.append({
                    "title": a.get("title"),
                    "url": a.get("link"),
                    "source": a.get("source"),
                    "published_at": a.get("date"),
                    "snippet": a.get("snippet"),
                })
        elif backend == "gdelt":
            # GDELT 2.0 Events API (no key). Use simple keyword search bounded by date window.
            # Docs: https://blog.gdeltproject.org/gdelt-2-0-our-global-world-in-realtime/
            # We'll query GDELT GDELTDoc 2.0 API via gdelt-bq gdelt-doc API endpoint.
            # For reliability, use the GDELT GDELTDoc (v2) url endpoint from gdeltdocs.
            import requests
            # GDELTDoc V2 search endpoint
            url = "https://api.gdeltproject.org/api/v2/doc/doc"
            # Try sequence of parameterizations to increase hit chance
            attempts = [
                {
                    "query": f"({query}) sourcelang:english sourcecountry:US",
                    "startdatetime": start.strftime("%Y%m%d%H%M%S"),
                    "enddatetime": end.strftime("%Y%m%d%H%M%S"),
                },
                {
                    "query": f"({query}) sourcelang:english",
                    "timespan": f"{(end - start).days}d",
                },
            ]
            for att in attempts:
                params = {
                    "mode": "ArtList",
                    "format": "JSON",
                    "maxrecords": 15,
                    **att,
                }
                try:
                    resp = requests.get(url, params=params, timeout=20)
                    resp.raise_for_status()
                    data = resp.json() or {}
                    arts = data.get("articles", []) or []
                    for a in arts:
                        results.append({
                            "title": a.get("title"),
                            "url": a.get("url"),
                            "source": a.get("sourceCommonName") or a.get("domain"),
                            "published_at": (a.get("seendate") or "")[:8],
                            "snippet": a.get("snippet") or a.get("socialimage") or a.get("domain"),
                        })
                    if results:
                        break
                except Exception:
                    continue
    except Exception:
        # Fail closed to empty
        return []

    return results


def _normalize_operator_name(name: str) -> str:
    # Strip corporate suffixes and punctuation to broaden search
    suffixes = [
        " inc", " llc", " ltd", " limited", " company", " co", " co.", " lp", " l.p.", " plc",
        " corp", " corporation", " holdings", " partners", " partnership",
    ]
    s = name.lower()
    for suf in suffixes:
        if s.endswith(suf):
            s = s[: -len(suf)]
            break
    # Remove commas and periods
    s = s.replace(",", " ").replace(".", " ")
    # Collapse whitespace
    s = " ".join(s.split())
    return s


def llm_assess(pipeline_name: str, anomaly_date: str, articles: List[Dict[str, Any]], mode: str) -> Dict[str, Any]:
    if mode == "stub" or os.getenv("NEWS_STUB") == "1":
        return {"relevance_score": None, "reason": "stub mode; no external calls"}
    key = os.getenv("OPENAI_API_KEY")
    if not key:
        return {"relevance_score": None, "reason": "OPENAI_API_KEY missing; skipped LLM assessment."}
    try:
        from openai import OpenAI
        client = OpenAI(api_key=key)
        bullet = []
        for a in articles[:8]:
            bullet.append(f"- {a.get('title')} | {a.get('source')} | {a.get('published_at')} | {a.get('url')}")
        prompt = (
            f"You are vetting news for relevance to natural gas pipeline anomalies.\n"
            f"Pipeline: {pipeline_name}\n"
            f"Anomaly date: {anomaly_date}\n"
            f"News candidates (7-day window):\n" + "\n".join(bullet) + "\n\n"
            f"Score relevance 0-5 and briefly justify (1-2 sentences). Return JSON with keys: relevance_score (0-5 int), reason (string)."
        )
        resp = client.chat.completions.create(
            model="gpt-4o-mini",
            messages=[
                {"role": "system", "content": "You return strict JSON only."},
                {"role": "user", "content": prompt},
            ],
            temperature=0.2,
        )
        text = resp.choices[0].message.content.strip()
        data = json.loads(text)
        return {
            "relevance_score": data.get("relevance_score"),
            "reason": data.get("reason"),
        }
    except Exception:
        return {"relevance_score": None, "reason": "LLM call failed; skipped."}


def main():
    ap = argparse.ArgumentParser(description="Link anomalies to news (stub/live)")
    ap.add_argument("--mode", choices=["auto", "stub", "live"], default="auto")
    ap.add_argument("--window-days", type=int, default=7, help="Half-window days around anomaly (default: 7 => ±7 days)")
    args = ap.parse_args()

    # Determine mode: stub if forced or no keys, else live
    mode = args.mode
    if os.getenv("NEWS_STUB") == "1":
        mode = "stub"
    elif mode == "auto":
        # If any backend available (gdelt requires none), choose live; LLM assessment still requires OPENAI_API_KEY.
        mode = "live"

    anomalies_csv = REPO_ROOT / "results" / "anomaly_detection" / "pipeline_rolling_zscore" / "pipeline_anomalies.csv"
    if not anomalies_csv.exists():
        print(f"Missing anomalies CSV: {anomalies_csv}")
        return

    df = pd.read_csv(anomalies_csv, parse_dates=["eff_gas_day"])  # from previous step
    df = df[df["is_anomaly"] == True].copy()
    if df.empty:
        print("No anomalies marked True; nothing to link.")
        return

    records = []
    for _, row in df.iterrows():
        pipeline_name = str(row["pipeline_name"])[:256]
        day = pd.to_datetime(row["eff_gas_day"]).to_pydatetime()
        start = day - timedelta(days=int(args.window_days))
        end = day + timedelta(days=int(args.window_days))
        # Broader query; avoid embedding exact date since API already bounds by date
        # Use quoted pipeline name to focus entity; include domain terms and regulators
        query = (
            f'"{pipeline_name}" natural gas pipeline outage incident maintenance disruption curtailment '
            f'force majeure leak explosion shutdown constraint PHMSA FERC DOT DOE'
        )
        articles = search_news(query, start, end, mode=mode)
        assessment = llm_assess(pipeline_name, date_str(day), articles, mode=mode)
        rec = {
            "pipeline_name": pipeline_name,
            "eff_gas_day": date_str(day),
            "window_start": date_str(start),
            "window_end": date_str(end),
            "query": query,
            "articles": articles,
            "llm_assessment": assessment,
        }
        records.append(rec)

    # Save JSONL
    jsonl_path = OUT_DIR / "news_links.jsonl"
    with jsonl_path.open("w", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    # Save CSV (flattened)
    flat_rows = []
    for r in records:
        base = {
            "pipeline_name": r["pipeline_name"],
            "eff_gas_day": r["eff_gas_day"],
            "window_start": r["window_start"],
            "window_end": r["window_end"],
            "relevance_score": (r.get("llm_assessment") or {}).get("relevance_score"),
            "reason": (r.get("llm_assessment") or {}).get("reason"),
        }
        arts = r.get("articles") or []
        if not arts:
            flat_rows.append({**base, "title": None, "url": None, "source": None, "published_at": None})
        else:
            for a in arts:
                flat_rows.append({
                    **base,
                    "title": a.get("title"),
                    "url": a.get("url"),
                    "source": a.get("source"),
                    "published_at": a.get("published_at"),
                })

    pd.DataFrame(flat_rows).to_csv(OUT_DIR / "news_links.csv", index=False)
    print(f"Saved news links to: {jsonl_path} and CSV next to it.")


if __name__ == "__main__":
    main()


