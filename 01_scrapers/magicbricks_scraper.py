"""
01_scrapers/magicbricks_scraper.py
===================================
RAW scraper for MagicBricks Bangalore listings.
Target : ~4,500 rows  (2,500 sale + 2,000 rent)

IMPORTANT
---------
This scraper intentionally does ZERO cleaning or parsing.
Every field is stored as the raw string scraped from the page.
You will get:
  - Prices like "₹ 45 L", "1.2 Cr", "₹45,00,000", None
  - Areas  like "1200 sq.ft", "1,200 - 1,500 Sq.Ft.", "1.2 Thousand sqft"
  - BHK    like "2 BHK", "2 BHK Apartment", buried inside raw_title
  - Floors like "5 out of 12", "5th Floor", "Ground Floor"
  - Mixed encoding, HTML entities, whitespace — all preserved
All parsing happens in the preprocessing notebook later.

Output
------
    raw/scraped_magicbricks.csv
"""

import time, random, logging, os
from datetime import datetime

import requests
from bs4 import BeautifulSoup
import pandas as pd

# ── Config ────────────────────────────────────────────────────────────────────
BASE_SALE = (
    "https://www.magicbricks.com/property-for-sale/residential-real-estate"
    "?proptype=Multistorey-Apartment,Builder-Floor-Apartment,Penthouse,"
    "Studio-Apartment,Residential-House,Villa"
    "&cityName=Bangalore&BudgetMin=500000&BudgetMax=100000000"
    "&page={page}"
)
BASE_RENT = (
    "https://www.magicbricks.com/property-for-rent/residential-real-estate"
    "?proptype=Multistorey-Apartment,Builder-Floor-Apartment,Penthouse,"
    "Studio-Apartment,Residential-House,Villa"
    "&cityName=Bangalore&page={page}"
)

MAX_PAGES        = 200
SLEEP_MIN        = 0.1
SLEEP_MAX        = 0.5
OUTPUT_DIR       = "raw"
OUTPUT_FILE      = os.path.join(OUTPUT_DIR, "scraped_magicbricks.csv")
LOG_FILE         = "logs/magicbricks.log"
CHECKPOINT_EVERY = 100

USER_AGENTS = [
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
    "(KHTML, like Gecko) Chrome/124.0.0.0 Safari/537.36",
    "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/605.1.15 "
    "(KHTML, like Gecko) Version/17.4 Safari/605.1.15",
    "Mozilla/5.0 (X11; Linux x86_64; rv:125.0) Gecko/20100101 Firefox/125.0",
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
    "(KHTML, like Gecko) Chrome/123.0.0.0 Safari/537.36 Edg/123.0.0.0",
]

os.makedirs("logs", exist_ok=True)
os.makedirs(OUTPUT_DIR, exist_ok=True)
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[logging.FileHandler(LOG_FILE), logging.StreamHandler()],
)
log = logging.getLogger("magicbricks")


def new_session():
    s = requests.Session()
    s.headers.update({
        "User-Agent": random.choice(USER_AGENTS),
        "Accept-Language": "en-US,en;q=0.9",
        "Accept-Encoding": "gzip, deflate, br",
        "Referer": "https://www.magicbricks.com/",
    })
    return s

def sleep():
    time.sleep(random.uniform(SLEEP_MIN, SLEEP_MAX))


# ── Detail page dump ──────────────────────────────────────────────────────────
def dump_detail_page(session, url: str, listing_type: str) -> dict:
    """
    Fetch one listing page and dump every visible text blob raw.
    No type conversion. No regex. No parsing.
    """
    row = {
        "source":       "magicbricks",
        "listing_url":  url,
        "listing_type": listing_type,   # "sale" or "rent" — derived from search URL, not page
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

    # ── Page title tag (raw)
    title_tag = soup.find("title")
    row["raw_page_title"] = title_tag.get_text() if title_tag else None

    # ── H1 heading — typically "2 BHK Apartment for Sale in Whitefield"
    h1 = soup.select_one("h1.mb-ldp__dtls--title") or soup.select_one("h1")
    row["raw_h1"] = h1.get_text(separator=" ") if h1 else None

    # ── Price block — raw string e.g. "₹ 45 L", "₹1.2 Cr", "₹25,000/month"
    for sel in [
        "[class*='mb-ldp__dtls--price']",
        "[class*='price']",
        "[itemprop='price']",
    ]:
        el = soup.select_one(sel)
        if el:
            row["raw_price"] = el.get_text(separator=" ")
            break

    # ── Every overview / detail list item — stored as raw label:value strings
    # Result: columns like raw_detail_0, raw_detail_1, ... (we don't know labels ahead of time)
    detail_items = soup.select(
        "[class*='mb-ldp__dtls--overview__list__'] li, "
        "[class*='overview-list'] li, "
        "[class*='detail-list'] li, "
        "[class*='prop-detail'] li"
    )
    raw_details_list = []
    for item in detail_items:
        # grab all text spans inside, join with "::"
        parts = [s.get_text(separator=" ", strip=True)
                 for s in item.select("span, div, label, strong, b")
                 if s.get_text(strip=True)]
        if parts:
            raw_details_list.append(" :: ".join(parts))
    row["raw_detail_items"] = " ||| ".join(raw_details_list) if raw_details_list else None

    # ── Also dump the whole details section as an unstructured text blob
    details_section = soup.select_one(
        "[class*='overview'], [class*='details-section'], [class*='property-detail']"
    )
    if details_section:
        row["raw_details_section_text"] = details_section.get_text(
            separator=" | ", strip=True
        )[:2000]

    # ── Address / locality block — raw
    for sel in [
        "[class*='mb-ldp__dtls--address']",
        "[class*='locality-name']",
        "[class*='address']",
        "[class*='location']",
    ]:
        el = soup.select_one(sel)
        if el:
            row["raw_address_block"] = el.get_text(separator=", ")
            break

    # ── Breadcrumb — often the cleanest locality signal
    breadcrumb = soup.select("nav[aria-label*='breadcrumb'] a, [class*='breadcrumb'] a")
    if breadcrumb:
        row["raw_breadcrumb"] = " > ".join(a.get_text(strip=True) for a in breadcrumb)

    # ── Amenities — one big pipe-separated blob
    amenity_items = soup.select(
        "[class*='amenities'] li, "
        "[class*='facility'] li, "
        "[class*='features'] li, "
        "[class*='Amenities'] li"
    )
    row["raw_amenities_blob"] = " | ".join(
        el.get_text(strip=True) for el in amenity_items
    ) if amenity_items else None

    # ── Property description free text
    for sel in [
        "[class*='description']",
        "[class*='about-property']",
        "[class*='prop-desc']",
    ]:
        el = soup.select_one(sel)
        if el:
            row["raw_description"] = el.get_text(separator=" ")[:1500]
            break

    # ── All table data on the page (raw dump)
    tables_raw = []
    for table in soup.select("table"):
        for tr in table.select("tr"):
            cells = [td.get_text(separator=" ", strip=True)
                     for td in tr.select("td, th")]
            if any(cells):
                tables_raw.append(" | ".join(cells))
    if tables_raw:
        row["raw_tables_dump"] = " ;; ".join(tables_raw)[:3000]

    # ── Open Graph meta tags (og:title, og:description, og:price, etc.)
    for meta in soup.select("meta[property^='og:'], meta[name]"):
        prop    = (meta.get("property") or meta.get("name") or "").replace(":", "_")
        content = meta.get("content", "")
        if prop and content and len(prop) < 50:
            row[f"raw_meta_{prop}"] = content[:300]

    # ── JSON-LD structured data — stored as raw string (NOT parsed into fields)
    # The preprocessing step will parse this. Here we just capture it.
    jsonld_scripts = soup.find_all("script", type="application/ld+json")
    if jsonld_scripts:
        row["raw_jsonld"] = " |||NEXT||| ".join(
            s.string or "" for s in jsonld_scripts if s.string
        )[:5000]

    # ── Any element with data-* attributes that look price/area related
    data_els = soup.select("[data-price], [data-area], [data-bhk], [data-locality]")
    for el in data_els[:10]:
        for attr, val in el.attrs.items():
            if attr.startswith("data-") and val:
                row[f"raw_attr_{attr}"] = str(val)[:200]

    return row


# ── Search page — extract all listing detail URLs ─────────────────────────────
def extract_detail_urls(soup: BeautifulSoup) -> list:
    urls = []
    for a in soup.select(
        "a[href*='/property-details/'], "
        "a[href*='/propertyDetails/'], "
        "a[href*='magicbricks.com/property']"
    ):
        href = a.get("href", "")
        if href.startswith("/"):
            href = "https://www.magicbricks.com" + href
        if href not in urls and "magicbricks.com" in href:
            urls.append(href)
    return urls


# ── Main scrape loop ──────────────────────────────────────────────────────────
def scrape(listing_type: str, url_template: str, target: int):
    session   = new_session()
    all_rows  = []
    seen_urls = set()
    page      = 1

    log.info(f"[MagicBricks] Starting '{listing_type}' | target={target}")

    while len(all_rows) < target and page <= MAX_PAGES:
        search_url = url_template.format(page=page)
        log.info(f"  Page {page} | rows so far: {len(all_rows)}")

        try:
            resp = session.get(search_url, timeout=20)
            resp.raise_for_status()
        except Exception as e:
            log.warning(f"  Search page error: {e}. Retry after 5s.")
            time.sleep(5)
            session = new_session()
            page += 1
            continue

        soup = BeautifulSoup(resp.text, "lxml")
        urls = extract_detail_urls(soup)

        if not urls:
            log.info(f"  No listings found on page {page}. Stopping.")
            break

        for detail_url in urls:
            if detail_url in seen_urls:
                continue
            seen_urls.add(detail_url)

            raw_row = dump_detail_page(session, detail_url, listing_type)
            all_rows.append(raw_row)
            sleep()

            if len(all_rows) % CHECKPOINT_EVERY == 0:
                pd.DataFrame(all_rows).to_csv(
                    f"raw/_chk_mb_{listing_type}.csv", index=False
                )
                log.info(f"  Checkpoint saved: {len(all_rows)} rows")

            if len(all_rows) >= target:
                break

        page += 1
        sleep()

    log.info(f"[MagicBricks] '{listing_type}' done — {len(all_rows)} rows")
    return all_rows


if __name__ == "__main__":
    sale_rows = scrape("sale", BASE_SALE, target=2500)
    rent_rows = scrape("rent", BASE_RENT, target=2000)

    df = pd.DataFrame(sale_rows + rent_rows)
    df.to_csv(OUTPUT_FILE, index=False)
    log.info(f"Saved {len(df)} rows → {OUTPUT_FILE}")
    print(f"\nShape: {df.shape}")
    print(f"Columns ({len(df.columns)}): {df.columns.tolist()}")
    print("\nSample of raw messiness:")
    for col in ["raw_h1", "raw_price", "raw_detail_items", "raw_address_block", "raw_amenities_blob"]:
        if col in df.columns:
            print(f"\n  [{col}]:", df[col].dropna().iloc[0] if df[col].notna().any() else "all NaN")