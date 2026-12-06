"""Canonical Parquet and provenance loaders for processed World Bank trade data."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_TRADE_PARQUET = PROJECT_ROOT / "data" / "processed" / "world_bank_trade.parquet"
DEFAULT_ECONOMIES_PARQUET = PROJECT_ROOT / "data" / "processed" / "economies.parquet"
DEFAULT_COVERAGE_PARQUET = PROJECT_ROOT / "data" / "processed" / "coverage_audit.parquet"
DEFAULT_PROVENANCE_PATH = PROJECT_ROOT / "data" / "processed" / "PROVENANCE.json"


def compute_sha256(path: Path) -> str:
    """Compute hex SHA-256 checksum for a file."""
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_provenance(path: str | Path = DEFAULT_PROVENANCE_PATH) -> dict:
    """Load data provenance JSON artifact."""
    with Path(path).open("r", encoding="utf-8") as fh:
        return json.load(fh)


def verify_parquet_checksum(
    parquet_path: str | Path = DEFAULT_TRADE_PARQUET,
    provenance_path: str | Path = DEFAULT_PROVENANCE_PATH,
) -> bool:
    """Verify SHA-256 integrity of ``world_bank_trade.parquet`` against ``PROVENANCE.json``."""
    prov = load_provenance(provenance_path)
    p = Path(parquet_path)
    if not p.exists():
        return False
    expected = prov.get("files", {}).get("world_bank_trade", {}).get("sha256")
    if not expected:
        return False
    return compute_sha256(p) == expected


def load_economies(path: str | Path = DEFAULT_ECONOMIES_PARQUET) -> pd.DataFrame:
    """Load canonical World Bank economy catalog."""
    return pd.read_parquet(Path(path))


def load_coverage_audit(path: str | Path = DEFAULT_COVERAGE_PARQUET) -> pd.DataFrame:
    """Load per-indicator, per-year sovereign reporting coverage audit."""
    return pd.read_parquet(Path(path))


def load_trade_data(
    path: str | Path = DEFAULT_TRADE_PARQUET,
    *,
    exclude_aggregates: bool = True,
    indicators: list[str] | None = None,
    start_year: int | None = None,
    end_year: int | None = None,
) -> pd.DataFrame:
    """Load canonical tidy trade dataset with safe sovereign filtering."""
    df = pd.read_parquet(Path(path))
    if exclude_aggregates:
        df = df[df["is_aggregate"].eq(False)]
    if indicators is not None:
        df = df[df["indicator_code"].isin(indicators)]
    if start_year is not None:
        df = df[df["year"] >= int(start_year)]
    if end_year is not None:
        df = df[df["year"] <= int(end_year)]
    return df.reset_index(drop=True)


__all__ = [
    "DEFAULT_COVERAGE_PARQUET",
    "DEFAULT_ECONOMIES_PARQUET",
    "DEFAULT_PROVENANCE_PATH",
    "DEFAULT_TRADE_PARQUET",
    "PROJECT_ROOT",
    "compute_sha256",
    "load_coverage_audit",
    "load_economies",
    "load_provenance",
    "load_trade_data",
    "verify_parquet_checksum",
]
