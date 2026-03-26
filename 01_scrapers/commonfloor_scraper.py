"""
01_scrapers/commonfloor_scraper.py
====================================
RAW scraper for CommonFloor Bangalore listings.
Target : ~3,000 rows  (1,600 sale + 1,400 rent)

CommonFloor often has society-level ratings and review scores.
We capture those as raw strings too — very useful for the model.

Output
------
    raw/scraped_commonfloor.csv
"""

import time, random, logging, os
from datetime import datetime

import requests
from bs4 import BeautifulSoup
import pandas as pd

# ── Config ────────────────────────────────────────────────────────────────────
BASE_SALE = (
    "https://www.commonfloor.com/listing-search"
    "?city=bangalore&transaction_type=buy"
    "&prop_type=apartment,villa,independent-house"
    "&page={page}"
)
BASE_RENT = (
    "https://www.commonfloor.com/listing-search"
    "?city=bangalore&transaction_type=rent"
    "&prop_type=apartment,villa,independent-house"
    "&page={page}"
)

MAX_PAGES        = 200
SLEEP_MIN        = 0.1
SLEEP_MAX        = 0.5
OUTPUT_DIR       = "raw"
OUTPUT_FILE      = os.path.join(OUTPUT_DIR, "scraped_commonfloor.csv")
LOG_FILE         = "logs/commonfloor.log"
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
log = logging.getLogger("commonfloor")


def new_session():
    s = requests.Session()
    s.headers.update({
        "User-Agent": random.choice(USER_AGENTS),
        "Accept-Language": "en-IN,en;q=0.9",
        "Referer": "https://www.commonfloor.com/",
    })
    return s

def sleep():
    time.sleep(random.uniform(SLEEP_MIN, SLEEP_MAX))


def dump_detail_page(session, url: str, listing_type: str) -> dict:
    row = {
        "source":       "commonfloor",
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

    t = soup.find("title")
    row["raw_page_title"] = t.get_text() if t else None

    h1 = soup.select_one("h1")
    row["raw_h1"] = h1.get_text(separator=" ") if h1 else None

    for sel in ["[class*='price']", "[class*='Price']", "[itemprop='price']"]:
        el = soup.select_one(sel)
        if el:
            row["raw_price"] = el.get_text(separator=" ")
            break

    items = soup.select(
        "[class*='detail'] li, [class*='overview'] li, "
        "[class*='feature'] li, [class*='specification'] li"
    )
    raw_items = [i.get_text(separator=" :: ", strip=True) for i in items if i.get_text(strip=True)]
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

    # ── CommonFloor-specific: society rating / review score
    for sel in ["[class*='rating']", "[class*='score']", "[class*='review']"]:
        el = soup.select_one(sel)
        if el:
            row["raw_society_rating_block"] = el.get_text(separator=" ", strip=True)[:300]
            break

    # All review/rating elements (may be multiple scores: maintenance, security, etc.)
    rating_els = soup.select("[class*='rating'], [class*='score']")
    if rating_els:
        row["raw_all_ratings"] = " ||| ".join(
            el.get_text(separator=" ", strip=True) for el in rating_els[:10]
        )

    table_rows = []
    for tr in soup.select("table tr"):
        cells = [td.get_text(separator=" ", strip=True) for td in tr.select("td, th")]
        if any(cells):
            table_rows.append(" | ".join(cells))
    if table_rows:
        row["raw_tables_dump"] = " ;; ".join(table_rows)[:3000]

    jsonld = soup.find_all("script", type="application/ld+json")
    if jsonld:
        row["raw_jsonld"] = " |||NEXT||| ".join(
            s.string or "" for s in jsonld if s.string
        )[:5000]

    for script in soup.find_all("script"):
        src = script.string or ""
        if any(kw in src for kw in ["window.__", "var pageData", "var propertyData"]):
            row["raw_page_script_data"] = src[:5000]
            break

    for meta in soup.select("meta[property^='og:'], meta[name]"):
        prop    = (meta.get("property") or meta.get("name") or "").replace(":", "_")
        content = meta.get("content", "")
        if prop and content and len(prop) < 60:
            row[f"raw_meta_{prop}"] = content[:300]

    return row


def extract_detail_urls(soup: BeautifulSoup) -> list:
    urls = []
    for a in soup.select("a[href*='/cf/'], a[href*='/listing']"):
        href = a.get("href", "")
        if href.startswith("/"):
            href = "https://www.commonfloor.com" + href
        if "commonfloor.com" in href and href not in urls:
            urls.append(href)
    # Generic fallback
    if not urls:
        for a in soup.select("a[href]"):
            href = a.get("href", "")
            if "commonfloor.com" in href and "/listing" in href and href not in urls:
                urls.append(href)
    return urls


def scrape(listing_type: str, url_template: str, target: int):
    session   = new_session()
    all_rows  = []
    seen_urls = set()
    page      = 1

    log.info(f"[CommonFloor] '{listing_type}' | target={target}")

    while len(all_rows) < target and page <= MAX_PAGES:
        search_url = url_template.format(page=page)
        log.info(f"  Page {page} | rows: {len(all_rows)}")

        try:
            resp = session.get(search_url, timeout=20)
            resp.raise_for_status()
        except Exception as e:
            log.warning(f"  Page error: {e}")
            time.sleep(5)
            session = new_session()
            page += 1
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
                    f"raw/_chk_cf_{listing_type}.csv", index=False
                )
                log.info(f"  Checkpoint: {len(all_rows)} rows")

            if len(all_rows) >= target:
                break

        page += 1
        sleep()

    log.info(f"[CommonFloor] '{listing_type}' done — {len(all_rows)} rows")
    return all_rows


if __name__ == "__main__":
    sale_rows = scrape("sale", BASE_SALE, 500)
    rent_rows = scrape("rent", BASE_RENT, 250)

    df = pd.DataFrame(sale_rows + rent_rows)
    df.to_csv(OUTPUT_FILE, index=False)
    log.info(f"Saved {len(df)} rows → {OUTPUT_FILE}")
    print(f"\nShape: {df.shape}")
    print(f"Columns ({len(df.columns)}): {df.columns.tolist()}")