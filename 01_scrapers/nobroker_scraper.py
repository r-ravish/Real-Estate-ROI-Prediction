"""
01_scrapers/nobroker_scraper.py
================================
RAW scraper for NoBroker Bangalore listings.
Target : ~4,000 rows  (2,200 sale + 1,800 rent)

NoBroker Strategy
-----------------
NoBroker has an undocumented internal API that returns JSON.
We try the API first (fast, more structured).
If the API is blocked/down, fall back to HTML scraping.

Even from the API — we dump the raw JSON string per item.
We do NOT unpack or parse individual API fields into columns.
The preprocessing step will handle that.

Output
------
    raw/scraped_nobroker.csv
"""

import time, random, logging, os
from datetime import datetime

import requests
from bs4 import BeautifulSoup
import pandas as pd

# ── Config ────────────────────────────────────────────────────────────────────
# NoBroker HTML listing URLs (API endpoints are blocked)
NB_API_SALE = ""  # API blocked — will skip to HTML fallback immediately
NB_API_RENT = ""  # API blocked — will skip to HTML fallback immediately
NB_HTML_SALE = "https://www.nobroker.in/flats-for-sale-in-bangalore_bangalore?page={page}"
NB_HTML_RENT = "https://www.nobroker.in/flats-for-rent-in-bangalore_bangalore?page={page}"

MAX_PAGES        = 200
SLEEP_MIN        = 0.1
SLEEP_MAX        = 0.5
OUTPUT_DIR       = "raw"
OUTPUT_FILE      = os.path.join(OUTPUT_DIR, "scraped_nobroker.csv")
LOG_FILE         = "logs/nobroker.log"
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
log = logging.getLogger("nobroker")


def new_session():
    s = requests.Session()
    s.headers.update({
        "User-Agent": random.choice(USER_AGENTS),
        "Accept-Language": "en-IN,en;q=0.9",
        "Referer": "https://www.nobroker.in/",
    })
    return s

def sleep():
    time.sleep(random.uniform(SLEEP_MIN, SLEEP_MAX))


# ── API path: dump each item's raw JSON string as one row ─────────────────────
def dump_api_item(item_dict: dict, listing_type: str) -> dict:
    """
    Store the entire API response item as a raw JSON string.
    Also pull a handful of top-level keys that are definitely useful
    for row identification — but as raw strings, no type conversion.
    """
    import json
    row = {
        "source":           "nobroker",
        "listing_type":     listing_type,
        "scraped_at":       datetime.utcnow().isoformat(),
        "data_path":        "api",
        # Raw dump of the entire item dict
        "raw_api_item_json": json.dumps(item_dict, ensure_ascii=False)[:6000],
        # A few raw identifiers for dedup purposes — NOT cleaned
        "raw_api_id":       str(item_dict.get("id") or item_dict.get("propertyId") or ""),
        "raw_api_slug":     str(item_dict.get("slug") or ""),
        "listing_url":      "https://www.nobroker.in/property/" + str(
                                item_dict.get("slug") or item_dict.get("id") or ""
                            ),
        "fetch_error":      None,
    }
    return row


# ── HTML fallback: dump detail page raw ───────────────────────────────────────
def dump_detail_page_html(session, url: str, listing_type: str) -> dict:
    row = {
        "source":       "nobroker",
        "listing_url":  url,
        "listing_type": listing_type,
        "scraped_at":   datetime.utcnow().isoformat(),
        "data_path":    "html",
        "fetch_error":  None,
    }

    try:
        resp = session.get(url, timeout=15)
        resp.raise_for_status()
        row["http_status"] = resp.status_code
    except Exception as e:
        log.warning(f"HTML fetch failed {url}: {e}")
        row["fetch_error"] = str(e)
        return row

    soup = BeautifulSoup(resp.text, "lxml")

    t = soup.find("title")
    row["raw_page_title"] = t.get_text() if t else None

    h1 = soup.select_one("h1")
    row["raw_h1"] = h1.get_text(separator=" ") if h1 else None

    for sel in ["[class*='price']", "[class*='Price']", "[class*='amount']"]:
        el = soup.select_one(sel)
        if el:
            row["raw_price"] = el.get_text(separator=" ")
            break

    items = soup.select(
        "[class*='detail'] li, [class*='overview'] li, "
        "[class*='feature'] li, [class*='highlight'] li"
    )
    raw_items = [item.get_text(separator=" :: ", strip=True) for item in items if item.get_text(strip=True)]
    row["raw_overview_items"] = " ||| ".join(raw_items) if raw_items else None

    for sel in ["[class*='location']", "[class*='address']", "[class*='locality']"]:
        el = soup.select_one(sel)
        if el:
            row["raw_address_block"] = el.get_text(separator=", ")
            break

    crumbs = soup.select("[class*='breadcrumb'] a")
    if crumbs:
        row["raw_breadcrumb"] = " > ".join(a.get_text(strip=True) for a in crumbs)

    amenity_items = soup.select("[class*='ameniti'] li, [class*='facility'] li")
    row["raw_amenities_blob"] = " | ".join(
        el.get_text(strip=True) for el in amenity_items
    ) if amenity_items else None

    for sel in ["[class*='description']", "[class*='about']"]:
        el = soup.select_one(sel)
        if el:
            row["raw_description"] = el.get_text(separator=" ")[:1500]
            break

    # NoBroker often injects Redux store or API payload into a <script>
    for script in soup.find_all("script"):
        src = script.string or ""
        if "window.__REDUX" in src or "window.__INITIAL" in src or "propertyData" in src:
            row["raw_page_script_data"] = src[:6000]
            break

    jsonld = soup.find_all("script", type="application/ld+json")
    if jsonld:
        row["raw_jsonld"] = " |||NEXT||| ".join(
            s.string or "" for s in jsonld if s.string
        )[:4000]

    for meta in soup.select("meta[property^='og:'], meta[name]"):
        prop    = (meta.get("property") or meta.get("name") or "").replace(":", "_")
        content = meta.get("content", "")
        if prop and content and len(prop) < 60:
            row[f"raw_meta_{prop}"] = content[:300]

    return row


# ── Extract HTML listing URLs ─────────────────────────────────────────────────
def extract_html_urls(soup: BeautifulSoup) -> list:
    urls = []
    for a in soup.select("a[href*='/property/']"):
        href = a.get("href", "")
        if href.startswith("/"):
            href = "https://www.nobroker.in" + href
        if "nobroker.in" in href and href not in urls:
            urls.append(href)
    return urls


# ── Scrape via API ────────────────────────────────────────────────────────────
def scrape_via_api(session, listing_type: str, api_url_template: str, target: int):
    rows = []
    page = 1

    log.info(f"[NoBroker] API path '{listing_type}' | target={target}")

    while len(rows) < target and page <= MAX_PAGES:
        url = api_url_template.format(page=page)
        log.info(f"  API page {page} | rows: {len(rows)}")
        try:
            resp = session.get(url, timeout=15)
            resp.raise_for_status()
            data = resp.json()

            # Try common API response structures
            items = (
                data.get("data", {}).get("properties")
                or data.get("data", {}).get("listings")
                or data.get("properties")
                or data.get("results")
                or []
            )

            if not items:
                log.info(f"  API returned 0 items on page {page}. Done.")
                break

            for item in items:
                rows.append(dump_api_item(item, listing_type))
                if len(rows) >= target:
                    break

            if len(rows) >= target:
                break

            page += 1
            sleep()

        except Exception as e:
            log.warning(f"  API error: {e}")
            break

    log.info(f"  API collected {len(rows)} rows")
    return rows


# ── Scrape via HTML fallback ──────────────────────────────────────────────────
def scrape_via_html(session, listing_type: str, html_url_template: str, target: int):
    rows     = []
    seen     = set()
    page     = 1

    log.info(f"[NoBroker] HTML fallback '{listing_type}' | target={target}")

    while len(rows) < target and page <= MAX_PAGES:
        url = html_url_template.format(page=page)
        log.info(f"  HTML page {page} | rows: {len(rows)}")
        try:
            resp = session.get(url, timeout=20)
            resp.raise_for_status()
            soup = BeautifulSoup(resp.text, "lxml")
            urls = extract_html_urls(soup)

            if not urls:
                log.info(f"  No listings on page {page}. Stopping.")
                break

            for detail_url in urls:
                if detail_url in seen:
                    continue
                seen.add(detail_url)
                rows.append(dump_detail_page_html(session, detail_url, listing_type))
                sleep()

                if len(rows) % CHECKPOINT_EVERY == 0:
                    pd.DataFrame(rows).to_csv(
                        f"raw/_chk_nb_html_{listing_type}.csv", index=False
                    )
                if len(rows) >= target:
                    break

            page += 1
            sleep()
        except Exception as e:
            log.warning(f"  HTML page error: {e}")
            break

    log.info(f"  HTML collected {len(rows)} rows")
    return rows


# ── Master scrape function ────────────────────────────────────────────────────
def scrape(listing_type: str, api_url_tpl: str, html_url_tpl: str, target: int):
    session = new_session()

    if api_url_tpl:
        rows = scrape_via_api(session, listing_type, api_url_tpl, target)
    else:
        log.info(f"[NoBroker] API disabled for '{listing_type}' — using HTML directly")
        rows = []

    if len(rows) < target * 0.5:
        log.info(f"API gave only {len(rows)} rows — switching to HTML fallback")
        extra = scrape_via_html(session, listing_type, html_url_tpl, target - len(rows))
        rows += extra

    # Checkpoint final
    if rows:
        pd.DataFrame(rows).to_csv(
            f"raw/_chk_nobroker_{listing_type}_final.csv", index=False
        )

    log.info(f"[NoBroker] '{listing_type}' total — {len(rows)} rows")
    return rows


if __name__ == "__main__":
    sale_rows = scrape("sale", NB_API_SALE, NB_HTML_SALE, 2000)
    rent_rows = scrape("rent", NB_API_RENT, NB_HTML_RENT, 1800)

    df = pd.DataFrame(sale_rows + rent_rows)
    df.to_csv(OUTPUT_FILE, index=False)
    log.info(f"Saved {len(df)} rows → {OUTPUT_FILE}")
    print(f"\nShape: {df.shape}")
    print(f"Columns ({len(df.columns)}): {df.columns.tolist()}")