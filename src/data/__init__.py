"""Data loading, coverage maturity auditing, and DuckDB analytical SQL layer."""

from src.data.coverage import compute_coverage_matrix, get_effective_complete_year
from src.data.loader import (
    DEFAULT_ECONOMIES_PARQUET,
    DEFAULT_PROVENANCE_PATH,
    DEFAULT_TRADE_PARQUET,
    load_economies,
    load_provenance,
    load_trade_data,
    verify_parquet_checksum,
)
from src.data.sql_queries import SQL_CATALOG, run_sql_query

__all__ = [
    "DEFAULT_ECONOMIES_PARQUET",
    "DEFAULT_PROVENANCE_PATH",
    "DEFAULT_TRADE_PARQUET",
    "SQL_CATALOG",
    "compute_coverage_matrix",
    "get_effective_complete_year",
    "load_economies",
    "load_provenance",
    "load_trade_data",
    "run_sql_query",
    "verify_parquet_checksum",
]
