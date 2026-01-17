"""
Utilities Module for Copper Market Intelligence Assistant

Provides shared utilities including:
- DuckDB connection management
- Database schema initialization
- Configuration constants
- Logging setup
- Date utilities
"""

import duckdb
import logging
from pathlib import Path
from contextlib import contextmanager
from typing import Optional

from src.config import (
    DB_SCHEMAS, 
    LOOKBACK_YEARS, 
    VOLATILITY_WINDOW, 
    MOMENTUM_SHORT, 
    MOMENTUM_LONG, 
    MA_SHORT, 
    MA_LONG, 
    N_REGIMES
)

# Configuration Constants
DB_PATH = Path(__file__).parent.parent / "data" / "copper.duckdb"

# Logging Setup
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)

def get_logger(name: str) -> logging.Logger:
    """Get a logger instance with the given name."""
    return logging.getLogger(name)


@contextmanager
def get_db_connection(db_path: Optional[Path] = None):
    """
    Context manager for DuckDB connections.
    
    Args:
        db_path: Path to DuckDB database file. Defaults to DB_PATH.
        
    Yields:
        DuckDB connection object
        
    Example:
        with get_db_connection() as conn:
            conn.execute("SELECT * FROM copper_prices")
    """
    if db_path is None:
        db_path = DB_PATH
    
    # Ensure data directory exists
    db_path.parent.mkdir(parents=True, exist_ok=True)
    
    conn = duckdb.connect(str(db_path))
    try:
        yield conn
    finally:
        conn.close()


def initialize_database():
    """
    Initialize DuckDB database with required schema.
    Derived dynamically from src.config.DB_SCHEMAS.
    """
    logger = get_logger(__name__)
    logger.info("Initializing database schema...")
    
    with get_db_connection() as conn:
        
        # Helper to generate CREATE TABLE SQL
        def create_table_sql(table_name: str, schema: dict, pk_col="date"):
            cols = [f"{col} {dtype}" for col, dtype in schema.items()]
            # Always add date PK if not in schema (assumed standard pattern)
            # but specific tables might need custom handling.
            
            # Special case handlings for existing logic compatibility:
            if table_name == "forward_curve":
                # Composite PK
                columns = "date DATE, " + ", ".join(cols) + ", PRIMARY KEY (date, contract)"
            elif pk_col:
                columns = f"{pk_col} DATE PRIMARY KEY, " + ", ".join(cols)
            else:
                columns = ", ".join(cols)
                
            return f"CREATE TABLE IF NOT EXISTS {table_name} ({columns})"

        # Execute creation for all defined schemas
        for table_name, schema in DB_SCHEMAS.items():
            sql = create_table_sql(table_name, schema)
            conn.execute(sql)
            logger.info(f"Verified table: {table_name}")
        
        # Market regimes table
        conn.execute("""
            CREATE TABLE IF NOT EXISTS regimes (
                date DATE PRIMARY KEY,
                regime_id INTEGER,
                regime_name VARCHAR,
                confidence DOUBLE
            )
        """)
        
        # Risk signals table
        conn.execute("""
            CREATE TABLE IF NOT EXISTS risk_signals (
                date DATE PRIMARY KEY,
                risk_level VARCHAR,
                risk_score DOUBLE,
                regime_name VARCHAR
            )
        """)
        
        logger.info("Database schema initialized successfully")


def validate_data_quality(conn, table_name: str, min_rows: int = 100) -> bool:
    """
    Validate data quality in a table.
    
    Args:
        conn: DuckDB connection
        table_name: Name of table to validate
        min_rows: Minimum number of rows expected
        
    Returns:
        True if data quality is acceptable, False otherwise
    """
    logger = get_logger(__name__)
    
    # Check row count
    result = conn.execute(f"SELECT COUNT(*) FROM {table_name}").fetchone()
    row_count = result[0] if result else 0
    
    if row_count < min_rows:
        logger.warning(f"Table {table_name} has only {row_count} rows (expected >= {min_rows})")
        return False
    
    logger.info(f"Table {table_name} has {row_count} rows")
    return True


def get_trading_days(start_date: str, end_date: str):
    """
    Get list of trading days between start and end dates.
    
    Note: This is a simplified version. In production, you'd use
    a proper trading calendar (e.g., pandas_market_calendars).
    
    Args:
        start_date: Start date (YYYY-MM-DD)
        end_date: End date (YYYY-MM-DD)
        
    Returns:
        List of trading day dates
    """
    import pandas as pd
    
    # Generate business days (excludes weekends)
    dates = pd.bdate_range(start=start_date, end=end_date)
    return dates.tolist()
