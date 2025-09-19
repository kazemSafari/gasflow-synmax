#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Fetch and stage external registries for entity reconciliation:
- PHMSA Operator IDs (OpIDs)  -> XLSX
- FERC Company Identifiers     -> XLSX
- GLEIF LEI Concatenated files -> ZIPs (Level 1, Level 2 RR, Level 2 REPEX)

Outputs under data/registries/ with SHA256s and a README.

EIA-176: requires a manual click via NGQS UI; see instructions emitted at the end.
"""

import hashlib, os, sys, re, time, json
from pathlib import Path
import requests
from bs4 import BeautifulSoup

OUTDIR = Path("data/registries")
OUTDIR.mkdir(parents=True, exist_ok=True)

UA = {"User-Agent": "Mozilla/5.0 (X11; Linux x86_64) Python requests"}

SOURCES = {
    # Official PHMSA OpIDs page lists a direct .xlsx link
    # Page: https://www.phmsa.dot.gov/data-and-statistics/pipeline/pipeline-operators-opids
    "phmsa_page": "https://www.phmsa.dot.gov/data-and-statistics/pipeline/pipeline-operators-opids",

    # FERC CID Listing page with a monthly XLSX anchor
    # Page: https://www.ferc.gov/media/ferc-cid-listing
    "ferc_page": "https://www.ferc.gov/media/ferc-cid-listing",

    # GLEIF concatenated files page contains direct leidata.gleif.org links for the latest day
    # Page: https://www.gleif.org/en/lei-data/gleif-concatenated-file/download-the-concatenated-file
    "gleif_page": "https://www.gleif.org/en/lei-data/gleif-concatenated-file/download-the-concatenated-file",
}

def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()

def fetch_binary(url: str, dest: Path):
    r = requests.get(url, headers=UA, timeout=120)
    r.raise_for_status()
    dest.write_bytes(r.content)
    print(f"[ok] {dest.name}  ({len(r.content):,} bytes)")

def scrape_first_xlsx(url: str) -> str:
    """Find the first anchor to an .xlsx on the page (absolute URL)."""
    r = requests.get(url, headers=UA, timeout=120)
    r.raise_for_status()
    soup = BeautifulSoup(r.text, "html.parser")
    for a in soup.find_all("a", href=True):
        href = a["href"]
        if href.lower().endswith(".xlsx"):
            # Normalize relative hrefs
            if href.startswith("http"):
                return href
            # build absolute
            from urllib.parse import urljoin
            return urljoin(url, href)
    raise RuntimeError(f"No .xlsx link found on {url}")

def fetch_phmsa():
    print("[*] PHMSA: locating .xlsx link…")
    xlsx_url = scrape_first_xlsx(SOURCES["phmsa_page"])
    dest = OUTDIR / "phmsa_opids.xlsx"
    print(f"    -> {xlsx_url}")
    fetch_binary(xlsx_url, dest)
    return dest, {"page": SOURCES["phmsa_page"], "file_url": xlsx_url}

def fetch_ferc_cid():
    print("[*] FERC: locating CID .xlsx link…")
    xlsx_url = scrape_first_xlsx(SOURCES["ferc_page"])
    dest = OUTDIR / "ferc_cid.xlsx"
    print(f"    -> {xlsx_url}")
    fetch_binary(xlsx_url, dest)
    return dest, {"page": SOURCES["ferc_page"], "file_url": xlsx_url}

def fetch_gleif():
    print("[*] GLEIF: parsing concatenated file links…")
    r = requests.get(SOURCES["gleif_page"], headers=UA, timeout=120)
    r.raise_for_status()
    soup = BeautifulSoup(r.text, "html.parser")
    # Look for 'leidata.gleif.org' anchors within “Latest Files” section
    links = [a["href"] for a in soup.find_all("a", href=True) if "leidata.gleif.org" in a["href"]]
    # Choose three targets (Level 1, RR, REPEX)
    level1 = next((u for u in links if "/concatenated-files/" in u and "/lei" in u), None)
    rr = next((u for u in links if "/concatenated-files/" in u and "/rr" in u), None)
    repex = next((u for u in links if "/concatenated-files/" in u and "/repex" in u), None)
    if not level1:
        raise RuntimeError("Could not find GLEIF Level 1 link on the page.")
    report = {}
    if level1:
        fetch_binary(level1, OUTDIR / "gleif_lei_level1.zip")
        report["level1"] = level1
    if rr:
        fetch_binary(rr, OUTDIR / "gleif_rr_level2.zip")
        report["rr"] = rr
    if repex:
        fetch_binary(repex, OUTDIR / "gleif_repex_level2.zip")
        report["repex"] = repex
    return report

def write_checksums():
    print("[*] Writing checksums…")
    lines = []
    for p in sorted(OUTDIR.glob("*")):
        if p.is_file() and p.name not in ("checksums.sha256", "README.md"):
            lines.append(f"{sha256(p)}  {p.name}")
    (OUTDIR / "checksums.sha256").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"[ok] checksums.sha256")

def write_readme(meta: dict):
    md = []
    md.append("# Registry snapshots\n")
    md.append(f"_Fetched on:_ {time.strftime('%Y-%m-%d %H:%M:%S %Z')}\n")
    md.append("## Sources\n")
    if "phmsa" in meta:
        md.append(f"- **PHMSA OpIDs** page: {meta['phmsa']['page']}\n")
        md.append(f"  - File: {meta['phmsa']['file_url']}\n")
    if "ferc" in meta:
        md.append(f"- **FERC CID** page: {meta['ferc']['page']}\n")
        md.append(f"  - File: {meta['ferc']['file_url']}\n")
    if "gleif" in meta:
        md.append(f"- **GLEIF Concatenated Files** page: {SOURCES['gleif_page']}\n")
        for k, v in meta["gleif"].items():
            md.append(f"  - {k}: {v}\n")
    md.append("\n## EIA-176 (manual)\n")
    md.append("Download via NGQS (rightmost download icon for the **ENTIRE** dataset → `all_ng_data.zip`).\n")
    (OUTDIR / "README.md").write_text("\n".join(md), encoding="utf-8")
    print("[ok] README.md")

def main():
    meta = {}
    try:
        phmsa_path, phmsa_meta = fetch_phmsa()
        meta["phmsa"] = phmsa_meta
    except Exception as e:
        print(f"[warn] PHMSA fetch failed: {e}")
    try:
        ferc_path, ferc_meta = fetch_ferc_cid()
        meta["ferc"] = ferc_meta
    except Exception as e:
        print(f"[warn] FERC fetch failed: {e}")
    try:
        gleif_meta = fetch_gleif()
        meta["gleif"] = gleif_meta
    except Exception as e:
        print(f"[warn] GLEIF fetch failed: {e}")

    write_checksums()
    write_readme(meta)

    print("\n[Next] EIA-176 (manual):")
    print("  1) Open https://www.eia.gov/naturalgas/ngqs/ in a browser.")
    print("  2) In the grid, click the **rightmost** download icon → downloads `all_ng_data.zip` (ENTIRE dataset).")
    print("  3) Move that ZIP into data/registries/ and optionally add its checksum to checksums.sha256.")
    print("     (Documented in the official NGQS user guide.)")

if __name__ == "__main__":
    main()
