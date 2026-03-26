"""
01_scrapers/99acres_scraper.py
================================
RAW scraper for 99acres Bangalore listings.
Target : ~4,000 rows  (2,200 sale + 1,800 rent)

IMPORTANT — zero cleaning. Raw strings only.
99acres often embeds JSON-LD structured data in <script> tags.
We capture the entire JSON blob as a raw string — NOT parsed into columns.
The preprocessing step will handle that.

Output
------
    raw/scraped_99acres.csv
"""

import time, random, logging, os
from datetime import datetime
import cloudscraper
from bs4 import BeautifulSoup
import pandas as pd

# ── Config ────────────────────────────────────────────────────────────────────
BASE_SALE = "https://www.99acres.com/property-in-bangalore-ffid-page-{page}"
BASE_RENT = "https://www.99acres.com/property-for-rent-in-bangalore-ffid-page-{page}"

MAX_PAGES        = 200
SLEEP_MIN        = 0.5
SLEEP_MAX        = 1.5
OUTPUT_DIR       = "raw"
OUTPUT_FILE      = os.path.join(OUTPUT_DIR, "scraped_99acres.csv")
LOG_FILE         = "logs/99acres.log"
CHECKPOINT_EVERY = 100

USER_AGENTS = [
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
    "(KHTML, like Gecko) Chrome/124.0.0.0 Safari/537.36",
    "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 "
    "(KHTML, like Gecko) Chrome/122.0.0.0 Safari/537.36",
    "Mozilla/5.0 (Macintosh; Intel Mac OS X 13_4) AppleWebKit/605.1.15 "
    "(KHTML, like Gecko) Version/17.3 Safari/605.1.15",
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64; rv:124.0) Gecko/20100101 Firefox/124.0",
]

os.makedirs("logs", exist_ok=True)
os.makedirs(OUTPUT_DIR, exist_ok=True)
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[logging.FileHandler(LOG_FILE), logging.StreamHandler()],
)
log = logging.getLogger("99acres")


def new_session():
    # Use cloudscraper for stable TLS/HTTP1.1 bypassing built for Cloudflare/Akamai
    s = cloudscraper.create_scraper(browser={'browser': 'chrome', 'platform': 'windows', 'mobile': False})
    s.headers.update({
        "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,image/avif,image/webp,*/*;q=0.8",
        "Accept-Language": "en-US,en;q=0.9",
        "Upgrade-Insecure-Requests": "1",
    })
    return s

def sleep():
    time.sleep(random.uniform(SLEEP_MIN, SLEEP_MAX))


# ── Detail page dump ──────────────────────────────────────────────────────────
def dump_detail_page(session, url: str, listing_type: str) -> dict:
    row = {
        "source":       "99acres",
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

    # ── H1 — e.g. "3 BHK Flat for Sale in Whitefield, Bangalore"
    h1 = soup.select_one("h1")
    row["raw_h1"] = h1.get_text(separator=" ") if h1 else None

    # ── Price
    for sel in [
        "[class*='price']",
        "[class*='Price']",
        "[itemprop='price']",
        "[class*='amount']",
    ]:
        el = soup.select_one(sel)
        if el:
            row["raw_price"] = el.get_text(separator=" ")
            break

    # ── Overview / key details — captured as one blob AND as individual items
    # 99acres has a summary table at the top — grab each cell pair raw
    overview_items = soup.select(
        "[class*='overview'] li, "
        "[class*='keydetail'] li, "
        "[class*='property-overview'] li, "
        "[class*='prop-detail'] li, "
        "[class*='detail-list'] li"
    )
    raw_items = []
    for item in overview_items:
        text = item.get_text(separator=" :: ", strip=True)
        if text:
            raw_items.append(text)
    row["raw_overview_items"] = " ||| ".join(raw_items) if raw_items else None

    # ── Full details section text blob
    for sel in ["[class*='detail']", "[class*='overview']", "[class*='prop-info']"]:
        el = soup.select_one(sel)
        if el:
            row["raw_details_blob"] = el.get_text(separator=" | ", strip=True)[:2000]
            break

    # ── Address / locality
    for sel in [
        "[class*='locality']",
        "[class*='address']",
        "[class*='location']",
        "[itemprop='address']",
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
        "[class*='ameniti'] li, "
        "[class*='facility'] li, "
        "[class*='feature'] li"
    )
    row["raw_amenities_blob"] = " | ".join(
        el.get_text(strip=True) for el in amenity_items
    ) if amenity_items else None

    # ── Description
    for sel in ["[class*='description']", "[class*='about']", "[class*='desc']"]:
        el = soup.select_one(sel)
        if el:
            row["raw_description"] = el.get_text(separator=" ")[:1500]
            break

    # ── All table data raw
    table_rows = []
    for tr in soup.select("table tr"):
        cells = [td.get_text(separator=" ", strip=True) for td in tr.select("td, th")]
        if any(cells):
            table_rows.append(" | ".join(cells))
    if table_rows:
        row["raw_tables_dump"] = " ;; ".join(table_rows)[:3000]

    # ── JSON-LD blobs (raw string — NOT parsed here)
    jsonld = soup.find_all("script", type="application/ld+json")
    if jsonld:
        row["raw_jsonld"] = " |||NEXT||| ".join(
            s.string or "" for s in jsonld if s.string
        )[:5000]

    # ── Open Graph / meta tags
    for meta in soup.select("meta[property^='og:'], meta[name]"):
        prop    = (meta.get("property") or meta.get("name") or "").replace(":", "_")
        content = meta.get("content", "")
        if prop and content and len(prop) < 60:
            row[f"raw_meta_{prop}"] = content[:300]

    # ── data-* attributes on key elements (99acres uses these a lot)
    for sel in ["[data-price]", "[data-area]", "[data-bedrooms]",
                "[data-bathrooms]", "[data-locality]"]:
        el = soup.select_one(sel)
        if el:
            for attr, val in el.attrs.items():
                if attr.startswith("data-") and val:
                    row[f"raw_attr_{attr}"] = str(val)[:200]

    return row


# ── Extract listing URLs from search results page ─────────────────────────────
def extract_detail_urls(soup: BeautifulSoup) -> list:
    urls = []
    for a in soup.select(
        "a[href*='99acres.com/'], "
        "a[href*='/property-details/'], "
        "a[href*='-for-sale-'], "
        "a[href*='-for-rent-']"
    ):
        href = a.get("href", "")
        if href.startswith("/"):
            href = "https://www.99acres.com" + href
        if "99acres.com" in href and href not in urls:
            # Property pages almost always contain -spid- (Sale/Rent Property ID) or -npid- (New Project ID)
            if "-spid-" in href or "-npid-" in href:
                urls.append(href)
    return urls


# ── Main scrape loop ──────────────────────────────────────────────────────────
def scrape(listing_type: str, url_template: str, target: int):
    session   = new_session()
    all_rows  = []
    seen_urls = set()
    page      = 1

    log.info(f"[99acres] '{listing_type}' | target={target}")

    while len(all_rows) < target and page <= MAX_PAGES:
        if page == 1:
            search_url = url_template.replace("-page-{page}", "")
        else:
            search_url = url_template.format(page=page)
        log.info(f"  Page {page} | rows: {len(all_rows)}")

        try:
            resp = session.get(search_url, timeout=20)
            resp.raise_for_status()
        except Exception as e:
            log.warning(f"  Search page error: {e}")
            log.info("  Sleeping for 15 seconds to avoid rate limiting...")
            time.sleep(15)
            session = new_session()
            # Don't increment page if it fails, retry it
            continue

        soup = BeautifulSoup(resp.text, "lxml")
        urls = extract_detail_urls(soup)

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
                    f"raw/_chk_99acres_{listing_type}.csv", index=False
                )
                log.info(f"  Checkpoint: {len(all_rows)} rows")

            if len(all_rows) >= target:
                break

        page += 1
        sleep()

    log.info(f"[99acres] '{listing_type}' done — {len(all_rows)} rows")
    return all_rows


if __name__ == "__main__":
    sale_rows = scrape("sale", BASE_SALE, 2200)
    rent_rows = scrape("rent", BASE_RENT, 1800)

    df = pd.DataFrame(sale_rows + rent_rows)
    df.to_csv(OUTPUT_FILE, index=False)
    log.info(f"Saved {len(df)} rows → {OUTPUT_FILE}")
    print(f"\nShape: {df.shape}")
    print(f"Columns ({len(df.columns)}): {df.columns.tolist()}")