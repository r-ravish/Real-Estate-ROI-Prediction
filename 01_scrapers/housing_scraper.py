"""
01_scrapers/housing_scraper.py
================================
RAW scraper for Housing.com Bangalore listings.
Target : ~4,000 rows  (2,200 sale + 1,800 rent)

Housing.com loads much of its data via React/Next.js — so HTML is sparse.
Best extraction paths:
  1. JSON-LD <script> tags (captured raw)
  2. __NEXT_DATA__ script tag (entire page state as JSON string — captured raw)
  3. Whatever HTML is server-rendered

Output
------
    raw/scraped_housing.csv
"""

import time, random, logging, os
from datetime import datetime

from curl_cffi import requests as cffi_requests
import re
from bs4 import BeautifulSoup
import pandas as pd

# ── Config ────────────────────────────────────────────────────────────────────
BASE_SALE = (
    "https://housing.com/in/buy/bangalore/bangalore"
    "?page={page}"
)
BASE_RENT = (
    "https://housing.com/in/rent/bangalore"
    "?page={page}"
)

MAX_PAGES        = 200
SLEEP_MIN        = 0.1
SLEEP_MAX        = 0.5
OUTPUT_DIR       = "raw"
OUTPUT_FILE      = os.path.join(OUTPUT_DIR, "scraped_housing.csv")
LOG_FILE         = "logs/housing.log"
CHECKPOINT_EVERY = 100

USER_AGENTS = [
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
    "(KHTML, like Gecko) Chrome/124.0.0.0 Safari/537.36",
    "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/605.1.15 "
    "(KHTML, like Gecko) Version/17.4 Safari/605.1.15",
    "Mozilla/5.0 (X11; Linux x86_64; rv:125.0) Gecko/20100101 Firefox/125.0",
]

os.makedirs("logs", exist_ok=True)
os.makedirs(OUTPUT_DIR, exist_ok=True)
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[logging.FileHandler(LOG_FILE), logging.StreamHandler()],
)
log = logging.getLogger("housing")


def new_session():
    # Use curl_cffi to bypass Datadome/Cloudflare
    s = cffi_requests.Session(impersonate="chrome")
    s.headers.update({
        "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,image/avif,image/webp,*/*;q=0.8",
        "Accept-Language": "en-IN,en;q=0.9,hi;q=0.8",
        "Upgrade-Insecure-Requests": "1",
    })
    return s

def sleep():
    time.sleep(random.uniform(SLEEP_MIN, SLEEP_MAX))


def dump_detail_page(session, url: str, listing_type: str) -> dict:
    row = {
        "source":       "housing",
        "listing_url":  url,
        "listing_type": listing_type,
        "scraped_at":   datetime.utcnow().isoformat(),
        "fetch_error":  None,
    }

    try:
        resp = session.get(url, timeout=15)
        resp.raise_for_status()
        row["http_status"] = resp.status_code
    except Exception as e:
        log.warning(f"Fetch failed {url}: {e}")
        row["fetch_error"] = str(e)
        return row

    soup = BeautifulSoup(resp.text, "lxml")

    # ── Page title
    t = soup.find("title")
    row["raw_page_title"] = t.get_text() if t else None

    # ── H1
    h1 = soup.select_one("h1")
    row["raw_h1"] = h1.get_text(separator=" ") if h1 else None

    # ── __NEXT_DATA__ script (Next.js page state — massive JSON blob, captured raw)
    next_data = soup.find("script", id="__NEXT_DATA__")
    if next_data and next_data.string:
        # Capture first 8000 chars — contains all listing data
        row["raw_next_data"] = next_data.string.strip()[:8000]

    # ── JSON-LD scripts (raw, not parsed)
    jsonld = soup.find_all("script", type="application/ld+json")
    if jsonld:
        row["raw_jsonld"] = " |||NEXT||| ".join(
            s.string or "" for s in jsonld if s.string
        )[:5000]

    # ── Price block
    for sel in [
        "[class*='price']", "[class*='Price']",
        "[itemprop='price']", "[class*='amount']",
    ]:
        el = soup.select_one(sel)
        if el:
            row["raw_price"] = el.get_text(separator=" ")
            break

    # ── All visible list items (key details) — raw blobs
    overview_items = soup.select(
        "[class*='overview'] li, [class*='detail'] li, "
        "[class*='feature'] li, [class*='highlight'] li"
    )
    raw_items = []
    for item in overview_items:
        t = item.get_text(separator=" :: ", strip=True)
        if t:
            raw_items.append(t)
    row["raw_overview_items"] = " ||| ".join(raw_items) if raw_items else None

    # ── Address / locality
    for sel in [
        "[class*='location']", "[class*='address']",
        "[class*='locality']", "[itemprop='address']",
    ]:
        el = soup.select_one(sel)
        if el:
            row["raw_address_block"] = el.get_text(separator=", ")
            break

    # ── Breadcrumb
    crumbs = soup.select("[class*='breadcrumb'] a, nav a")
    if crumbs:
        row["raw_breadcrumb"] = " > ".join(a.get_text(strip=True) for a in crumbs)

    # ── Amenities blob
    amenity_items = soup.select(
        "[class*='ameniti'] li, [class*='facility'] li, [class*='feature'] li"
    )
    row["raw_amenities_blob"] = " | ".join(
        el.get_text(strip=True) for el in amenity_items
    ) if amenity_items else None

    # ── Description
    for sel in ["[class*='description']", "[class*='about']"]:
        el = soup.select_one(sel)
        if el:
            row["raw_description"] = el.get_text(separator=" ")[:1500]
            break

    # ── All table rows raw
    table_rows = []
    for tr in soup.select("table tr"):
        cells = [td.get_text(separator=" ", strip=True) for td in tr.select("td, th")]
        if any(cells):
            table_rows.append(" | ".join(cells))
    if table_rows:
        row["raw_tables_dump"] = " ;; ".join(table_rows)[:3000]

    # ── Meta OG tags
    for meta in soup.select("meta[property^='og:'], meta[name]"):
        prop    = (meta.get("property") or meta.get("name") or "").replace(":", "_")
        content = meta.get("content", "")
        if prop and content and len(prop) < 60:
            row[f"raw_meta_{prop}"] = content[:300]

    # ── Any data-* attrs on elements
    for attr_name in ["data-price", "data-area", "data-bhk",
                      "data-locality", "data-lat", "data-lng"]:
        el = soup.select_one(f"[{attr_name}]")
        if el:
            row[f"raw_attr_{attr_name}"] = el.get(attr_name, "")[:200]

    return row


def extract_detail_urls(html_text: str) -> list:
    urls = []
    # Extract URLs directly from raw NextJS JSON blob using regex
    buy_matches = re.findall(r'(/in/buy/\w+/page/[0-9]+-[a-zA-Z0-9-]+)', html_text)
    rent_matches = re.findall(r'(/rent/[0-9]+-[a-zA-Z0-9-]+)', html_text)
    
    matches = set(buy_matches + rent_matches)
    for m in matches:
        if m.startswith("/in/"):
            urls.append("https://housing.com" + m)
        else:
            urls.append("https://housing.com/in" + m if m.startswith("/rent") else "https://housing.com" + m)
    return urls


def scrape(listing_type: str, url_template: str, target: int):
    session   = new_session()
    all_rows  = []
    seen_urls = set()
    page      = 1

    log.info(f"[Housing] '{listing_type}' | target={target}")

    while len(all_rows) < target and page <= MAX_PAGES:
        search_url = url_template.format(page=page)
        log.info(f"  Page {page} | rows: {len(all_rows)}")

        try:
            resp = session.get(search_url, timeout=20)
            if resp.status_code != 200:
                raise Exception(f"HTTP {resp.status_code}")
        except Exception as e:
            log.warning(f"  Page error: {e}")
            log.info("  Sleeping 10s and retrying...")
            time.sleep(10)
            session = new_session()
            continue

        urls = extract_detail_urls(resp.text)

        if not urls:
            log.info(f"  No listings on page {page}. Stopping.")
            break

        for detail_url in urls:
            if detail_url in seen_urls:
                continue
            seen_urls.add(detail_url)
            all_rows.append(dump_detail_page(session, detail_url, listing_type))
            sleep()

            if len(all_rows) % CHECKPOINT_EVERY == 0:
                pd.DataFrame(all_rows).to_csv(
                    f"raw/_chk_housing_{listing_type}.csv", index=False
                )
                log.info(f"  Checkpoint: {len(all_rows)} rows")

            if len(all_rows) >= target:
                break

        page += 1
        sleep()

    log.info(f"[Housing] '{listing_type}' done — {len(all_rows)} rows")
    return all_rows


if __name__ == "__main__":
    sale_rows = scrape("sale", BASE_SALE, 2000)
    rent_rows = scrape("rent", BASE_RENT, 1500)

    df = pd.DataFrame(sale_rows + rent_rows)
    df.to_csv(OUTPUT_FILE, index=False)
    log.info(f"Saved {len(df)} rows → {OUTPUT_FILE}")
    print(f"\nShape: {df.shape}")
    print(f"Columns ({len(df.columns)}): {df.columns.tolist()}")