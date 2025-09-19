#!/usr/bin/env python3
"""
Embed external CSS/JS assets into a Folium HTML file by inlining CDN links.

Usage:
  python scripts/embed_cdn_assets.py <input_html> <output_html>
"""

from __future__ import annotations

import re
import sys
from pathlib import Path

import requests


SCRIPT_RE = re.compile(
    r"<script[^>]*src=['\"](http[s]?://[^'\"]+)['\"][^>]*></script>",
    re.IGNORECASE,
)

LINK_RE = re.compile(
    r"<link[^>]*rel=['\"]?stylesheet['\"]?[^>]*href=['\"](http[s]?://[^'\"]+)['\"][^>]*/?>",
    re.IGNORECASE,
)


def inline_assets(html: str) -> str:
    session = requests.Session()
    cache: dict[str, str] = {}

    def fetch(url: str) -> str:
        if url in cache:
            return cache[url]
        resp = session.get(url, timeout=30)
        resp.raise_for_status()
        cache[url] = resp.text
        return cache[url]

    def repl_link(m: re.Match) -> str:
        url = m.group(1)
        try:
            css = fetch(url)
            return f"<style>\n{css}\n</style>"
        except Exception as e:  # noqa: BLE001
            print(f"WARN: failed to fetch CSS {url}: {e}")
            return m.group(0)

    def repl_script(m: re.Match) -> str:
        url = m.group(1)
        try:
            js = fetch(url)
            return f"<script>\n{js}\n</script>"
        except Exception as e:  # noqa: BLE001
            print(f"WARN: failed to fetch JS {url}: {e}")
            return m.group(0)

    # Order matters: CSS first, then JS
    html = LINK_RE.sub(repl_link, html)
    html = SCRIPT_RE.sub(repl_script, html)
    return html


def main() -> None:
    if len(sys.argv) != 3:
        print("Usage: python scripts/embed_cdn_assets.py <input_html> <output_html>")
        sys.exit(2)

    in_path = Path(sys.argv[1])
    out_path = Path(sys.argv[2])
    html = in_path.read_text(encoding="utf-8")
    new_html = inline_assets(html)
    out_path.write_text(new_html, encoding="utf-8")
    print(f"Wrote embedded HTML to {out_path}")


if __name__ == "__main__":
    main()


