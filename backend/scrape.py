"""Step 1 — download the corpus from the Wikipedia API as plain text.

Run: python -m scrape
"""
import sys
import time

import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

import config

API = "https://en.wikipedia.org/w/api.php"
UA = "bioenergetics-rag/0.1 (educational practice project)"
THROTTLE_S = 0.5  # be polite; the API 429s on a tight loop

_session = requests.Session()
_session.headers["User-Agent"] = UA
_session.mount(
    "https://",
    HTTPAdapter(
        max_retries=Retry(
            total=5, backoff_factor=1.0, status_forcelist=(429, 500, 502, 503, 504)
        )
    ),
)


def fetch_page(title: str) -> str | None:
    """Return the plaintext extract of a Wikipedia page, or None if missing."""
    r = _session.get(
        API,
        params={
            "action": "query",
            "prop": "extracts",
            "explaintext": "true",
            "redirects": "1",
            "format": "json",
            "titles": title,
        },
        timeout=30,
    )
    r.raise_for_status()
    pages = r.json()["query"]["pages"]
    page = next(iter(pages.values()))
    if "missing" in page:
        return None
    return page.get("extract") or None


def scrape_all(pages: list[str] | None = None, force: bool = False) -> dict[str, int]:
    """Download every page into data/raw/<slug>.txt. Failures don't stop the run.

    Already-downloaded pages are skipped unless `force`, so re-running is cheap.
    """
    config.RAW_DIR.mkdir(parents=True, exist_ok=True)
    results: dict[str, int] = {}
    for title in pages or config.PAGES:
        dest = config.RAW_DIR / f"{title}.txt"
        if dest.exists() and not force:
            results[title] = len(dest.read_text(encoding="utf-8"))
            print(f"  cached {title:42s} {results[title]:>8,d} chars")
            continue
        time.sleep(THROTTLE_S)
        try:
            text = fetch_page(title)
        except Exception as e:  # network/HTTP — report and keep going
            print(f"  ERROR {title}: {e}", file=sys.stderr)
            results[title] = 0
            continue
        if not text:
            print(f"  MISSING {title}", file=sys.stderr)
            results[title] = 0
            continue
        dest.write_text(text, encoding="utf-8")
        results[title] = len(text)
        print(f"  ok {title:45s} {len(text):>8,d} chars")
    return results


if __name__ == "__main__":
    res = scrape_all()
    ok = sum(1 for v in res.values() if v)
    print(f"\n{ok}/{len(res)} pages, {sum(res.values()):,d} chars total")
    print("Cost: $0.00 (Wikipedia API is free)")
