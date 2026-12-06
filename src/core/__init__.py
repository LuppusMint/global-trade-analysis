"""Core infrastructure: bounded DuckDB configuration and dimensional unit contracts."""

from src.core.duckdb_helper import configure, connect, settings
from src.core.units import (
    INDICATOR_SPECS,
    IndicatorSpec,
    InvalidAggregationError,
    UnitMismatchError,
    safe_aggregate,
    validate_single_unit,
)

__all__ = [
    "INDICATOR_SPECS",
    "IndicatorSpec",
    "InvalidAggregationError",
    "UnitMismatchError",
    "configure",
    "connect",
    "safe_aggregate",
    "settings",
    "validate_single_unit",
]
