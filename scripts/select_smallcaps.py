#!/usr/bin/env python3
"""
Select the 30 small-cap stocks for the size comparison (H2) by a fixed,
pre-registered rule, and record exactly how they were chosen.

Rule (decided before looking at any returns or news):
  1. Universe: current S&P SmallCap 600 constituents (Wikipedia list).
  2. Drop tickers already in the stocks table and tickers containing "." or
     "/" (share classes that the data providers spell differently).
  3. Shuffle the universe with a fixed seed (SEED).
  4. Walk the shuffled list and keep a stock only if, on the selection date:
       - last close >= MIN_PRICE ($5), and
       - median daily dollar volume over the last 60 trading days
         >= MIN_DOLLAR_VOLUME ($2M), and
       - daily price history starts on or before HISTORY_START, so the stock
         covers the same full-history period as the large caps.
  5. The first N_SELECT stocks that pass are the sample; the next N_RESERVE
     that pass are reserves, used in order only if a selected stock later
     fails price or news ingestion completely.

News coverage is deliberately NOT a selection criterion: choosing small caps
because they are in the news would bias the sample toward the stocks where
sentiment is most likely to matter. --check-news only reports coverage.

Known limitation: using today's constituents introduces survivorship bias
(stocks that left the index are not eligible); this is stated in the report.

Usage:
    python scripts/select_smallcaps.py                 # select, write report
    python scripts/select_smallcaps.py --check-news    # + Finnhub coverage
    python scripts/select_smallcaps.py --insert        # + add to stocks table
                                                       #   (size_group='small')
Requires: pandas, lxml, yfinance; finnhub-python for --check-news;
supabase + .env (SUPABASE_URL, SUPABASE_SERVICE_ROLE_KEY) for the exclusion
of existing tickers and for --insert.
"""

import os
import sys
import json
import time
import argparse
import logging
from datetime import date, datetime, timedelta, timezone
from io import StringIO
from pathlib import Path

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Pre-registered constants: do not change after the first run
# ---------------------------------------------------------------------------
SEED = 20261224
N_SELECT = 30
N_RESERVE = 10
MIN_PRICE = 5.0
MIN_DOLLAR_VOLUME = 2_000_000
VOLUME_WINDOW = 60
HISTORY_START = "2021-01-04"
NEWS_CHECK_DAYS = 30

WIKI_URL = "https://en.wikipedia.org/wiki/List_of_S%26P_600_companies"
REPORT_PATH = Path("models") / "smallcap_selection.json"


# ---------------------------------------------------------------------------
# Universe
# ---------------------------------------------------------------------------

def fetch_universe() -> pd.DataFrame:
    """Current S&P 600 constituents: ticker, company, sector, industry."""
    import requests
    html = requests.get(
        WIKI_URL, headers={"User-Agent": "Mozilla/5.0 (research project)"}, timeout=30
    ).text
    tables = pd.read_html(StringIO(html))
    table = next(t for t in tables if "Symbol" in t.columns)
    sector = next((c for c in table.columns if "Sector" in str(c)), None)
    industry = next((c for c in table.columns if "Sub-Industry" in str(c)), None)
    company = next((c for c in table.columns if c in ("Company", "Security")), None)
    out = pd.DataFrame({
        "ticker": table["Symbol"].astype(str).str.strip(),
        "company_name": table[company] if company else None,
        "sector": table[sector] if sector else None,
        "industry": table[industry] if industry else None,
    })
    return out.drop_duplicates("ticker").reset_index(drop=True)


def existing_tickers() -> set[str]:
    """Tickers already in the stocks table (empty set if Supabase is not set up)."""
    try:
        from dotenv import load_dotenv
        from supabase import create_client
        load_dotenv()
        client = create_client(os.environ["SUPABASE_URL"],
                               os.environ["SUPABASE_SERVICE_ROLE_KEY"])
        rows = client.table("stocks").select("ticker").execute().data
        return {r["ticker"] for r in rows}
    except Exception as e:  # noqa: BLE001
        logger.warning(f"Could not read stocks table ({e}); no tickers excluded")
        return set()


# ---------------------------------------------------------------------------
# Eligibility
# ---------------------------------------------------------------------------

def check_eligibility(ticker: str, history: pd.DataFrame | None) -> tuple[bool, str, dict]:
    """Apply the price, liquidity and history rules to one ticker's daily data."""
    if history is None or history.empty or "Close" not in history:
        return False, "no price data", {}
    h = history.dropna(subset=["Close", "Volume"])
    if h.empty:
        return False, "no price data", {}
    first = h.index.min().strftime("%Y-%m-%d")
    last_close = float(h["Close"].iloc[-1])
    recent = h.tail(VOLUME_WINDOW)
    med_dollar_vol = float((recent["Close"] * recent["Volume"]).median())
    stats = {"last_close": round(last_close, 2),
             "median_dollar_volume_60d": round(med_dollar_vol),
             "first_price_date": first}
    if first > HISTORY_START:
        return False, f"history starts {first} (after {HISTORY_START})", stats
    if last_close < MIN_PRICE:
        return False, f"last close ${last_close:.2f} < ${MIN_PRICE:.0f}", stats
    if med_dollar_vol < MIN_DOLLAR_VOLUME:
        return False, (f"median dollar volume ${med_dollar_vol:,.0f} < "
                       f"${MIN_DOLLAR_VOLUME:,.0f}"), stats
    return True, "eligible", stats


def download_history(tickers: list[str]) -> dict[str, pd.DataFrame]:
    """Daily OHLCV from HISTORY_START - 30 days to today, one batch per 50 tickers."""
    import yfinance as yf
    start = (datetime.strptime(HISTORY_START, "%Y-%m-%d") - timedelta(days=30)).strftime("%Y-%m-%d")
    out = {}
    for i in range(0, len(tickers), 50):
        batch = tickers[i:i + 50]
        data = yf.download(batch, start=start, interval="1d", group_by="ticker",
                           auto_adjust=False, progress=False, threads=True)
        for t in batch:
            try:
                out[t] = data[t] if len(batch) > 1 else data
            except KeyError:
                out[t] = None
        logger.info(f"Downloaded {min(i + 50, len(tickers))}/{len(tickers)}")
    return out


def select(universe: pd.DataFrame, histories: dict[str, pd.DataFrame]) -> dict:
    order = np.random.default_rng(SEED).permutation(len(universe))
    shuffled = universe.iloc[order].reset_index(drop=True)
    selected, reserves, rejected = [], [], []
    for rank, row in enumerate(shuffled.itertuples(index=False), 1):
        if len(selected) >= N_SELECT and len(reserves) >= N_RESERVE:
            break
        ok, reason, stats = check_eligibility(row.ticker, histories.get(row.ticker))
        entry = {"shuffle_rank": rank, "ticker": row.ticker,
                 "company_name": row.company_name, "sector": row.sector,
                 "industry": row.industry, **stats}
        if not ok:
            rejected.append({**entry, "reason": reason})
        elif len(selected) < N_SELECT:
            selected.append(entry)
        else:
            reserves.append(entry)
    return {"selected": selected, "reserves": reserves, "rejected": rejected,
            "examined": len(selected) + len(reserves) + len(rejected)}


# ---------------------------------------------------------------------------
# Optional: news coverage report and insertion
# ---------------------------------------------------------------------------

def news_coverage(tickers: list[str]) -> dict[str, int]:
    """Finnhub company-news article counts over the last NEWS_CHECK_DAYS days."""
    import finnhub
    from dotenv import load_dotenv
    load_dotenv()
    client = finnhub.Client(api_key=os.environ["FINNHUB_API_KEY"])
    to = date.today()
    frm = to - timedelta(days=NEWS_CHECK_DAYS)
    counts = {}
    for t in tickers:
        for attempt in range(3):
            try:
                counts[t] = len(client.company_news(t, _from=frm.isoformat(), to=to.isoformat()) or [])
                break
            except Exception as e:  # noqa: BLE001
                logger.warning(f"{t}: {e}; retrying")
                time.sleep(5 * (attempt + 1))
        time.sleep(1.1)  # free tier: 60 calls/min
    return counts


def insert_stocks(rows: list[dict]) -> None:
    from dotenv import load_dotenv
    from supabase import create_client
    load_dotenv()
    client = create_client(os.environ["SUPABASE_URL"], os.environ["SUPABASE_SERVICE_ROLE_KEY"])
    payload = [{"ticker": r["ticker"], "company_name": r["company_name"],
                "sector": r["sector"], "industry": r["industry"],
                "is_active": True, "size_group": "small"} for r in rows]
    client.table("stocks").upsert(payload, on_conflict="ticker").execute()
    logger.info(f"Upserted {len(payload)} small caps into stocks (size_group='small')")


# ---------------------------------------------------------------------------

def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--check-news", action="store_true")
    ap.add_argument("--insert", action="store_true")
    args = ap.parse_args()

    if REPORT_PATH.exists() and not args.insert and not args.check_news:
        logger.error(f"{REPORT_PATH} already exists: the selection is made once. "
                     "Delete it only if you are deliberately re-running the rule.")
        sys.exit(1)

    if REPORT_PATH.exists():
        report = json.loads(REPORT_PATH.read_text())
        logger.info(f"Using the recorded selection from {report['selection_date']}")
    else:
        universe = fetch_universe()
        n_universe = len(universe)
        taken = existing_tickers()
        odd = universe["ticker"].str.contains(r"[./]")
        excluded = {"already_in_stocks_table": sorted(set(universe["ticker"]) & taken),
                    "share_class_tickers": sorted(universe.loc[odd, "ticker"])}
        universe = universe[~odd & ~universe["ticker"].isin(taken)].reset_index(drop=True)
        logger.info(f"Universe {n_universe}, eligible to draw {len(universe)}")

        histories = download_history(universe["ticker"].tolist())
        result = select(universe, histories)
        report = {
            "selection_date": datetime.now(timezone.utc).strftime("%Y-%m-%d"),
            "rule": {"seed": SEED, "n_select": N_SELECT, "n_reserve": N_RESERVE,
                     "min_price": MIN_PRICE, "min_median_dollar_volume": MIN_DOLLAR_VOLUME,
                     "volume_window_days": VOLUME_WINDOW, "history_start": HISTORY_START,
                     "news_coverage_used_for_selection": False,
                     "universe_source": WIKI_URL},
            "universe_size": n_universe,
            "excluded_before_draw": excluded,
            "examined": result["examined"],
            "rejected": result["rejected"],
            "selected": result["selected"],
            "reserves": result["reserves"],
            "sector_counts": pd.Series([s["sector"] for s in result["selected"]])
                               .value_counts().to_dict(),
            "limitations": ["Current constituents only: survivorship bias.",
                            "Index membership and prices as of the selection date."],
        }
        if len(result["selected"]) < N_SELECT:
            logger.error(f"Only {len(result['selected'])} stocks passed the rule")

    if args.check_news:
        tickers = [s["ticker"] for s in report["selected"] + report["reserves"]]
        counts = news_coverage(tickers)
        report["news_coverage_last_30d"] = {"checked_on": date.today().isoformat(),
                                            "counts": counts}
        zero = [t for t in tickers if counts.get(t, 0) == 0]
        logger.info(f"News coverage checked; tickers with no articles: {zero or 'none'}")

    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    REPORT_PATH.write_text(json.dumps(report, indent=2, default=str))
    logger.info(f"Wrote {REPORT_PATH}")
    for s in report["selected"]:
        logger.info(f"  {s['shuffle_rank']:>4} {s['ticker']:<6} ${s['last_close']:>8.2f} "
                    f"${s['median_dollar_volume_60d'] / 1e6:>6.1f}M  {s['sector']}")

    if args.insert:
        insert_stocks(report["selected"])


if __name__ == "__main__":
    main()
