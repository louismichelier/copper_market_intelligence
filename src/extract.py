"""
Data Extraction Module for Copper Market Intelligence Assistant

Extracts market data from external sources and stores in DuckDB:
- Copper futures prices (HG=F) - Primary commodity
- USD Index (DXY) - Macro correlation factor
- Forward curve contracts - Supply-demand signals

Implements caching to handle rate limits and avoid redundant downloads.
"""

import os
import logging
import pandas as pd
import yfinance as yf
from datetime import datetime, timedelta
from typing import Optional
from src.utils import get_db_connection, initialize_database, get_logger, LOOKBACK_YEARS

logger = get_logger(__name__)

DATA_DIR = "data"
COPPER_TICKER = "HG=F"
USD_INDEX_TICKER = "DX-Y.NYB"

def _load_or_fetch(ticker: str, name: str, cache_file: str, years: int = LOOKBACK_YEARS) -> pd.DataFrame:
    """
    Helper function to load data from local CSV cache or fetch new data from yfinance.
    
    Args:
        ticker: Yahoo Finance ticker symbol
        name: Human-readable name for logging
        cache_file: Filename for the CSV cache in DATA_DIR
        years: Number of years to look back if no cache exists
        
    Returns:
        DataFrame containing historical data
    """
    if not os.path.exists(DATA_DIR):
        os.makedirs(DATA_DIR)
        
    cache_path = os.path.join(DATA_DIR, cache_file)
    today = datetime.now().date()
    
    df_cache = pd.DataFrame()
    # Default start date (if no cache)
    start_date = (datetime.now() - timedelta(days=years * 365)).date()
    
    # 1. Check cache
    if os.path.exists(cache_path):
        try:
            df_cache = pd.read_csv(cache_path)
            if not df_cache.empty and 'date' in df_cache.columns:
                df_cache['date'] = pd.to_datetime(df_cache['date'])
                last_date = df_cache['date'].max().date()
                
                if last_date >= today:
                    logger.info(f"Cache for {name} is up to date ({last_date}).")
                    return df_cache
                
                # Fetch only new data starting from next day
                start_date = last_date + timedelta(days=1)
                logger.info(f"Found cache for {name} up to {last_date}. Fetching new data from {start_date}...")
            else:
                logger.warning(f"Cache for {name} exists but is empty or invalid. downloading full history.")
        except Exception as e:
            logger.error(f"Error reading cache for {name}: {e}. Downloading full history.")
    else:
        logger.info(f"No cache found for {name}. Downloading {years} years of history...")

    # 2. Fetch data (if needed)
    if start_date <= today:
        try:
            # yfinance expects date strings or datetime objects
            new_data = yf.download(ticker, start=start_date, end=datetime.now(), progress=False)
            
            if not new_data.empty:
                # Flattern MultiIndex columns if present (common in recent yfinance)
                if isinstance(new_data.columns, pd.MultiIndex):
                    new_data.columns = new_data.columns.get_level_values(0)
                
                new_data = new_data.reset_index()
                new_data.columns = [col.lower() for col in new_data.columns]
                new_data['ticker'] = ticker
                
                # Ensure date column matches cache format
                new_data['date'] = pd.to_datetime(new_data['date'])
                
                # Filter columns to keep schema consistent/clean
                cols_to_keep = ['date', 'open', 'high', 'low', 'close', 'volume', 'ticker']
                # Only keep columns that exist
                cols_to_keep = [c for c in cols_to_keep if c in new_data.columns]
                new_data = new_data[cols_to_keep]

                logger.info(f"Downloaded {len(new_data)} new rows for {name}.")
                
                # 3. Append and Save
                if not df_cache.empty:
                    combined_df = pd.concat([df_cache, new_data], ignore_index=True)
                    # Deduplicate just in case
                    combined_df = combined_df.drop_duplicates(subset=['date'], keep='last')
                else:
                    combined_df = new_data
                
                combined_df.sort_values('date', inplace=True)
                combined_df.to_csv(cache_path, index=False)
                return combined_df
            else:
                logger.info(f"No new data found for {name} from {start_date}.")
                return df_cache
        except Exception as e:
            logger.error(f"Failed to download data for {name}: {e}")
            # Return cache if available, else empty info is better than crash
            return df_cache
            
    return df_cache

def get_copper_data(years: int = LOOKBACK_YEARS) -> pd.DataFrame:
    """
    Get copper futures (HG=F) price data.
    Uses local cache if available.
    """
    return _load_or_fetch(COPPER_TICKER, "Copper Futures", "copper_futures.csv", years)

def get_usd_index_data(years: int = LOOKBACK_YEARS) -> pd.DataFrame:
    """
    Get USD Index (DXY) data.
    Uses local cache if available.
    """
    return _load_or_fetch(USD_INDEX_TICKER, "USD Index", "usd_index.csv", years)

def get_forward_curve_data(years: int = LOOKBACK_YEARS) -> pd.DataFrame:
    """
    Get forward curve data.
    Currently simulates the curve based on spot price as no direct free API is available.
    Caches the generated curve to avoid re-calculation/re-fetching dependencies constantly.
    """
    # For simulation, we need the underlying spot price
    copper_df = get_copper_data(years)
    
    if copper_df.empty:
        logger.error("Cannot generate forward curve without copper spot data.")
        return pd.DataFrame()

    cache_path = os.path.join(DATA_DIR, "forward_curve.csv")
    
    # Check if we need to regenerate/update
    # Since this is simulated from copper_df, we can usually just regenerate it efficiently
    # But to satisfy requirements, we'll check cache or just overwrite it with the full simulation
    # for simplicity and consistency with the "latest data" from copper.
    
    # However, if we want to be strict about 'downloading' only new data, 
    # we would assume there's an external source. 
    # Since we are simulating, we will just regenerate the full curve based on the latest copper data.
    
    logger.info("Generating forward curve data based on copper spot prices...")
    
    forward_data = []
    for _, row in copper_df.iterrows():
        date = row['date']
        spot_price = row['close']
        
        # Spot contract
        forward_data.append({
            'date': date,
            'contract': 'spot',
            'close': spot_price
        })
        
        # Simulate 3M, 6M, 12M contracts (Contango: Future > Spot)
        forward_data.append({
            'date': date,
            'contract': '3M',
            'close': spot_price * 1.005
        })
        
        forward_data.append({
            'date': date,
            'contract': '6M',
            'close': spot_price * 1.010
        })
        
        forward_data.append({
            'date': date,
            'contract': '12M',
            'close': spot_price * 1.015
        })
        
    forward_df = pd.DataFrame(forward_data)
    
    # Cache it
    forward_df.to_csv(cache_path, index=False)
    
    return forward_df


def store_data_in_db():
    """
    Orchestrate extraction and storage into DuckDB.
    Maintains compatibility with main.py.
    """
    logger.info("Starting data extraction and storage pipeline...")
    
    # Initialize database
    initialize_database()
    
    # Extract data (using new cached functions)
    copper_df = get_copper_data()
    usd_df = get_usd_index_data()
    forward_df = get_forward_curve_data()
    
    # Validate extraction
    if copper_df.empty:
        logger.error("Copper data extraction failed. Aborting.")
        return False
    
    # Store in DuckDB
    try:
        with get_db_connection() as conn:
            # Store copper prices
            if not copper_df.empty:
                logger.info(f"Storing {len(copper_df)} copper price records")
                conn.execute("DELETE FROM copper_prices")
                
                # Align columns
                cols = ['date', 'open', 'high', 'low', 'close', 'volume', 'ticker']
                # Ensure df has these columns (handling potential casing issues)
                df_to_store = copper_df[cols].copy()
                
                conn.register("df_copper", df_to_store)
                conn.execute(f"INSERT INTO copper_prices ({', '.join(cols)}) SELECT {', '.join(cols)} FROM df_copper")
                conn.unregister("df_copper")
            
            # Store USD Index
            if not usd_df.empty:
                logger.info(f"Storing {len(usd_df)} USD Index records")
                conn.execute("DELETE FROM usd_index")
                
                cols = ['date', 'close']
                df_to_store = usd_df[cols].copy()
                
                conn.register("df_usd", df_to_store)
                conn.execute(f"INSERT INTO usd_index ({', '.join(cols)}) SELECT {', '.join(cols)} FROM df_usd")
                conn.unregister("df_usd")
            
            # Store forward curve
            if not forward_df.empty:
                logger.info(f"Storing {len(forward_df)} forward curve records")
                conn.execute("DELETE FROM forward_curve")
                
                cols = ['date', 'contract', 'close']
                df_to_store = forward_df[cols].copy()
                
                conn.register("df_forward", df_to_store)
                conn.execute(f"INSERT INTO forward_curve ({', '.join(cols)}) SELECT {', '.join(cols)} FROM df_forward")
                conn.unregister("df_forward")
            
            # Verify
            count = conn.execute("SELECT COUNT(*) FROM copper_prices").fetchone()[0]
            logger.info(f"Total copper records in DB: {count}")
            
        logger.info("Data extraction and storage completed successfully")
        return True
        
    except Exception as e:
        logger.error(f"Error storing data in DuckDB: {e}", exc_info=True)
        return False

if __name__ == "__main__":
    # Configure logging for standalone run
    logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(name)s - %(levelname)s - %(message)s')
    store_data_in_db()
