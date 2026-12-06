"""Reproducible World Bank Open Data API v2 ingestion into canonical Parquet.

Downloads the official World Bank economy catalog and 11 macroeconomic trade,
GDP, openness, and tariff indicators (1990-2025) under CC BY 4.0, enforces
dimensional metadata, writes atomic Parquet artifacts, audits annual sovereign
coverage maturity, and records SHA-256 provenance with relative paths only.
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import math
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.core.units import INDICATOR_SPECS  # noqa: E402
from src.data.coverage import compute_coverage_matrix, get_effective_complete_year  # noqa: E402
from src.data.loader import compute_sha256  # noqa: E402

BASE_API_URL = "https://api.worldbank.org/v2"
COUNTRIES_ENDPOINT = f"{BASE_API_URL}/country"
DEFAULT_START_YEAR = 1990
DEFAULT_END_YEAR = 2025
REQUEST_TIMEOUT = (10, 45)
MAX_READ_RETRIES = 4


def _build_session() -> requests.Session:
    """Create a resilient HTTP session with exponential backoff retries."""
    session = requests.Session()
    session.headers.update({"User-Agent": "global-trade-analysis/1.0 (World Bank CC-BY-4.0 client)"})
    retry = Retry(
        total=5,
        backoff_factor=1.5,
        status_forcelist=[429, 500, 502, 503, 504],
        allowed_methods=["GET"],
        raise_on_status=False,
    )
    adapter = HTTPAdapter(max_retries=retry)
    session.mount("https://", adapter)
    session.mount("http://", adapter)
    return session


def _fetch_json_with_retry(
    session: requests.Session, url: str, params: dict[str, str | int]
) -> tuple[dict, list[dict]]:
    """Fetch a World Bank API v2 JSON page with explicit timeout retry handling."""
    last_err: Exception | None = None
    for attempt in range(1, MAX_READ_RETRIES + 1):
        try:
            resp = session.get(url, params=params, timeout=REQUEST_TIMEOUT)
            resp.raise_for_status()
            payload = resp.json()
            if not isinstance(payload, list) or len(payload) < 2:
                raise ValueError(f"Unexpected World Bank API payload structure for {url}: {payload}")
            meta = payload[0] or {}
            rows = payload[1] or []
            return meta, rows
        except (requests.exceptions.RequestException, ValueError) as exc:
            last_err = exc
            if attempt < MAX_READ_RETRIES:
                sleep_s = 2.0 * attempt
                print(
                    f"  [retry {attempt}/{MAX_READ_RETRIES - 1}] {url} ({exc.__class__.__name__}); "
                    f"sleeping {sleep_s:.1f}s..."
                )
                time.sleep(sleep_s)
    raise RuntimeError(f"Failed to fetch {url} after {MAX_READ_RETRIES} attempts") from last_err


def fetch_economies(session: requests.Session) -> pd.DataFrame:
    """Fetch the official World Bank economy catalog and aggregate flags."""
    all_rows: list[dict] = []
    page = 1
    while True:
        meta, rows = _fetch_json_with_retry(
            session,
            COUNTRIES_ENDPOINT,
            params={"format": "json", "per_page": 400, "page": page},
        )
        all_rows.extend(rows)
        total_pages = int(meta.get("pages", 1))
        if page >= total_pages:
            break
        page += 1

    records = []
    for item in all_rows:
        iso3 = str(item.get("id") or "").strip()
        if not iso3:
            continue
        region_info = item.get("region") or {}
        income_info = item.get("incomeLevel") or {}
        region_id = str(region_info.get("id") or "").strip()
        region_name = str(region_info.get("value") or "").strip()
        income_id = str(income_info.get("id") or "").strip()
        income_name = str(income_info.get("value") or "").strip()
        is_aggregate = region_id == "NA"
        records.append(
            {
                "iso3": iso3,
                "iso2": str(item.get("iso2Code") or "").strip(),
                "country": str(item.get("name") or "").strip(),
                "region_id": region_id,
                "region": region_name,
                "income_level_id": income_id,
                "income_level": income_name,
                "is_aggregate": bool(is_aggregate),
            }
        )

    df = (
        pd.DataFrame(records)
        .drop_duplicates(subset=["iso3"])
        .sort_values(["is_aggregate", "iso3"])
        .reset_index(drop=True)
    )
    return df


def fetch_indicator_series(
    session: requests.Session,
    indicator_code: str,
    start_year: int,
    end_year: int,
) -> tuple[pd.DataFrame, dict[str, str]]:
    """Download a paginated indicator series across all economies from World Bank API v2."""
    endpoint = f"{BASE_API_URL}/country/all/indicator/{indicator_code}"
    page = 1
    raw_rows: list[dict] = []
    last_updated = ""
    total_pages = 1

    while page <= total_pages:
        meta, rows = _fetch_json_with_retry(
            session,
            endpoint,
            params={
                "date": f"{start_year}:{end_year}",
                "format": "json",
                "per_page": 2000,
                "page": page,
            },
        )
        total_pages = int(meta.get("pages", 1))
        if not last_updated and meta.get("lastupdated"):
            last_updated = str(meta["lastupdated"])
        raw_rows.extend(rows)
        page += 1

    spec = INDICATOR_SPECS[indicator_code]
    parsed = []
    for row in raw_rows:
        val = row.get("value")
        if val is None:
            continue
        try:
            num_val = float(val)
        except (TypeError, ValueError):
            continue
        if not math.isfinite(num_val):
            continue

        iso3 = str(row.get("countryiso3code") or "").strip()
        if not iso3:
            continue
        try:
            year = int(row.get("date"))
        except (TypeError, ValueError):
            continue

        parsed.append(
            {
                "iso3": iso3,
                "year": year,
                "indicator_code": spec.code,
                "indicator_name": spec.canonical_name,
                "unit": spec.unit,
                "agg_method": spec.agg_method,
                "value": num_val,
            }
        )

    df = pd.DataFrame(parsed)
    meta_info = {
        "endpoint": f"{endpoint}?date={start_year}:{end_year}&format=json&per_page=2000",
        "lastupdated": last_updated,
        "pages": str(total_pages),
        "raw_records": str(len(raw_rows)),
        "non_null_records": str(len(df)),
    }
    return df, meta_info


def _atomic_write_parquet(df: pd.DataFrame, target: Path) -> None:
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = target.with_suffix(".parquet.tmp")
    df.to_parquet(tmp_path, index=False, compression="snappy")
    os.replace(tmp_path, target)


def _atomic_write_json(payload: dict, target: Path) -> None:
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = target.with_suffix(".json.tmp")
    with tmp_path.open("w", encoding="utf-8") as fh:
        json.dump(payload, fh, indent=2)
        fh.write("\n")
    os.replace(tmp_path, target)


def run_ingestion(
    output_dir: Path,
    start_year: int = DEFAULT_START_YEAR,
    end_year: int = DEFAULT_END_YEAR,
) -> dict:
    """Execute full deterministic ingestion and write Parquet + PROVENANCE.json."""
    session = _build_session()
    try:
        print("Fetching World Bank economy catalog...")
        economies_df = fetch_economies(session)
        valid_iso3 = set(economies_df["iso3"].tolist())
        n_sov = int((~economies_df["is_aggregate"]).sum())
        n_agg = int(economies_df["is_aggregate"].sum())
        print(f"  Catalog loaded: {n_sov} sovereign/territory economies, {n_agg} aggregates.")

        frames: list[pd.DataFrame] = []
        indicator_meta: dict[str, dict[str, str]] = {}

        for idx, code in enumerate(INDICATOR_SPECS, start=1):
            print(f"[{idx}/{len(INDICATOR_SPECS)}] Fetching {code}...")
            ind_df, meta = fetch_indicator_series(session, code, start_year, end_year)
            if not ind_df.empty:
                ind_df = ind_df[ind_df["iso3"].isin(valid_iso3)].copy()
                frames.append(ind_df)
            indicator_meta[code] = meta
            print(
                f"  -> {len(ind_df)} matched rows (lastupdated={meta['lastupdated']}, pages={meta['pages']})"
            )
    finally:
        session.close()

    if not frames:
        raise RuntimeError("No indicator records were downloaded from the World Bank API.")

    combined = pd.concat(frames, ignore_index=True)
    combined = combined.merge(
        economies_df[["iso3", "country", "region", "income_level", "is_aggregate"]],
        on="iso3",
        how="inner",
    )

    ordered_cols = [
        "iso3",
        "country",
        "region",
        "income_level",
        "is_aggregate",
        "year",
        "indicator_code",
        "indicator_name",
        "unit",
        "agg_method",
        "value",
    ]
    combined = combined[ordered_cols].copy()
    combined["year"] = combined["year"].astype(np.int16)
    combined["is_aggregate"] = combined["is_aggregate"].astype(bool)
    combined["value"] = combined["value"].astype(np.float64)

    combined = (
        combined.drop_duplicates(subset=["iso3", "year", "indicator_code"])
        .sort_values(["indicator_code", "is_aggregate", "iso3", "year"])
        .reset_index(drop=True)
    )

    dup_count = int(combined.duplicated(subset=["iso3", "year", "indicator_code"]).sum())
    if dup_count != 0:
        raise AssertionError(f"Duplicate keys detected after deduplication: {dup_count}")

    coverage_df = compute_coverage_matrix(combined, total_sovereigns=n_sov)

    trade_path = output_dir / "world_bank_trade.parquet"
    economies_path = output_dir / "economies.parquet"
    coverage_path = output_dir / "coverage_audit.parquet"
    provenance_path = output_dir / "PROVENANCE.json"

    _atomic_write_parquet(combined, trade_path)
    _atomic_write_parquet(economies_df, economies_path)
    _atomic_write_parquet(coverage_df, coverage_path)

    effective_bounds = {
        code: {
            "max_complete_year": get_effective_complete_year(coverage_df, code),
            "last_year_with_data": int(
                coverage_df.loc[
                    (coverage_df["indicator_code"] == code)
                    & (coverage_df["sovereign_count"] > 0),
                    "year",
                ].max()
            )
            if (
                coverage_df.loc[
                    (coverage_df["indicator_code"] == code)
                    & (coverage_df["sovereign_count"] > 0)
                ].shape[0]
                > 0
            )
            else None,
            "unit": INDICATOR_SPECS[code].unit,
            "agg_method": INDICATOR_SPECS[code].agg_method,
            "lastupdated": indicator_meta[code]["lastupdated"],
            "endpoint": indicator_meta[code]["endpoint"],
        }
        for code in INDICATOR_SPECS
    }

    provenance = {
        "dataset": "World Bank Open Data - World Development Indicators (WDI)",
        "api_version": "v2",
        "license": "CC BY 4.0",
        "license_url": "https://datacatalog.worldbank.org/public-licenses#cc-by",
        "citation": (
            "World Bank. World Development Indicators (WDI), World Bank Open Data API v2. "
            "https://data.worldbank.org/"
        ),
        "downloaded_at_utc": dt.datetime.now(dt.UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "year_range_requested": [int(start_year), int(end_year)],
        "economy_counts": {
            "sovereign_and_territories": n_sov,
            "world_bank_aggregates": n_agg,
            "total_catalog_entries": int(len(economies_df)),
        },
        "row_counts": {
            "world_bank_trade": int(len(combined)),
            "sovereign_rows": int((~combined["is_aggregate"]).sum()),
            "aggregate_rows": int(combined["is_aggregate"].sum()),
            "coverage_audit_rows": int(len(coverage_df)),
        },
        "indicators": effective_bounds,
        "files": {
            "world_bank_trade": {
                "path": "data/processed/world_bank_trade.parquet",
                "sha256": compute_sha256(trade_path),
                "bytes": int(trade_path.stat().st_size),
            },
            "economies": {
                "path": "data/processed/economies.parquet",
                "sha256": compute_sha256(economies_path),
                "bytes": int(economies_path.stat().st_size),
            },
            "coverage_audit": {
                "path": "data/processed/coverage_audit.parquet",
                "sha256": compute_sha256(coverage_path),
                "bytes": int(coverage_path.stat().st_size),
            },
        },
    }
    _atomic_write_json(provenance, provenance_path)
    print(f"Wrote canonical dataset to data/processed/ ({len(combined):,} rows).")
    return provenance


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=PROJECT_ROOT / "data" / "processed",
        help="Destination directory for Parquet and provenance artifacts.",
    )
    parser.add_argument("--start-year", type=int, default=DEFAULT_START_YEAR)
    parser.add_argument("--end-year", type=int, default=DEFAULT_END_YEAR)
    args = parser.parse_args()
    run_ingestion(args.output_dir, start_year=args.start_year, end_year=args.end_year)


if __name__ == "__main__":
    main()
