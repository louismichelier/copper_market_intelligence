"""
Configuration and Constants for Copper Market Intelligence Assistant.

This module serves as the SINGLE SOURCE OF TRUTH for:
- Feature names (raw and normalized)
- Table schemas
- Pipeline configuration parameters
"""

from typing import List, Dict

# =============================================================================
# Feature Definitions
# =============================================================================

# Raw features calculated in transform.py
RAW_FEATURES: List[str] = [
    'volatility',
    'momentum_short',
    'momentum_long',
    'ma_50',
    'ma_200',
    'ma_ratio',        # Added: Was calculated but not stored/explicitly tracked
    'forward_slope',
    'usd_index',
]

# Features to be normalized for ML (subset of RAW_FEATURES + potentially others)
# We strictly use the '_norm' suffix for normalized versions.
FEATURES_TO_NORMALIZE: List[str] = [
    'volatility',
    'momentum_short',
    'momentum_long',
    'ma_ratio',
    'forward_slope',
    'usd_index',
]

# Normalized feature names (automatically derived to ensure consistency)
NORMALIZED_FEATURES: List[str] = [f"{f}_norm" for f in FEATURES_TO_NORMALIZE]

# All columns expected in the 'features' table (excluding primary key 'date')
FEATURES_TABLE_COLUMNS: List[str] = [
    'close',   # Reference price
    'returns', # Intermediate calc
] + RAW_FEATURES + NORMALIZED_FEATURES

# =============================================================================
# Pipeline Parameters
# =============================================================================

LOOKBACK_YEARS = 5
VOLATILITY_WINDOW = 20  # Trading days
MOMENTUM_SHORT = 10     # Short-term momentum window
MOMENTUM_LONG = 30      # Long-term momentum window
MA_SHORT = 50           # Short moving average
MA_LONG = 200           # Long moving average
N_REGIMES = 3           # Number of market regimes to detect

# =============================================================================
# Database Configuration
# =============================================================================

# Explicit Schema Definitions for DuckDB
# format: table_name -> {column_name: data_type}
# Note: 'date' is always assumed to be PRIMARY KEY DATE in utils.py creation logic
DB_SCHEMAS: Dict[str, Dict[str, str]] = {
    "copper_prices": {
        "open": "DOUBLE",
        "high": "DOUBLE",
        "low": "DOUBLE",
        "close": "DOUBLE",
        "volume": "BIGINT",
        "ticker": "VARCHAR"
    },
    "usd_index": {
        "close": "DOUBLE"
    },
    # forward_curve has composite PK, handled specially in utils.py, but cols listed here
    "forward_curve": {
        "contract": "VARCHAR",
        "close": "DOUBLE"
    },
    "features": {col: "DOUBLE" for col in FEATURES_TABLE_COLUMNS},
    "regimes": {
        "regime_id": "INTEGER",
        "regime_name": "VARCHAR",
        "confidence": "DOUBLE"
    },
    "risk_signals": {
        "risk_level": "VARCHAR",
        "risk_score": "DOUBLE",
        "regime_name": "VARCHAR"
    }
}
