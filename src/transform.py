"""
Data Transformation Module for Copper Market Intelligence Assistant

Engineers financial features from raw market data:
- Volatility measures (market uncertainty)
- Momentum indicators (trend strength)
- Moving averages (trend identification)
- Forward curve slope (supply-demand signals)
- Feature normalization for ML

Economic Logic:
Each feature captures a different aspect of market behavior:
- High volatility → Uncertainty, potential regime shift
- Strong momentum → Conviction in trend direction
- MA crossovers → Trend reversals
- Forward curve slope → Supply-demand expectations
"""

import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
from src.utils import get_db_connection, get_logger
from src.config import (
    VOLATILITY_WINDOW, 
    MOMENTUM_SHORT, 
    MOMENTUM_LONG, 
    MA_SHORT, 
    MA_LONG,
    FEATURES_TO_NORMALIZE,
    FEATURES_TABLE_COLUMNS,
    RAW_FEATURES,
    NORMALIZED_FEATURES
)

logger = get_logger(__name__)


def compute_returns(df: pd.DataFrame) -> pd.DataFrame:
    """
    Compute daily log returns.
    
    Economic Context:
    Log returns are preferred in finance because:
    - They are time-additive (multi-period returns = sum of single-period returns)
    - They are symmetric (10% gain followed by 10% loss ≠ 0 in simple returns)
    - They approximate normal distribution better
    
    Args:
        df: DataFrame with 'close' column
        
    Returns:
        DataFrame with 'returns' column added
    """
    df = df.copy()
    df['returns'] = np.log(df['close'] / df['close'].shift(1))
    return df


def compute_volatility(df: pd.DataFrame, window: int = VOLATILITY_WINDOW) -> pd.DataFrame:
    """
    Compute rolling volatility (annualized).
    
    Economic Context:
    Volatility measures market uncertainty and risk:
    - Low volatility → Stable market, predictable conditions
    - High volatility → Uncertainty, potential regime change
    - Volatility clustering → Periods of calm vs. turbulence
    
    Used for:
    - Risk management (position sizing)
    - Regime detection (stress vs. expansion)
    - Option pricing
    
    Args:
        df: DataFrame with 'returns' column
        window: Rolling window size (trading days)
        
    Returns:
        DataFrame with 'volatility' column added
    """
    df = df.copy()
    
    # Rolling standard deviation of returns
    rolling_std = df['returns'].rolling(window=window).std()
    
    # Annualize (assuming 252 trading days per year)
    df['volatility'] = rolling_std * np.sqrt(252)
    
    return df


def compute_momentum(df: pd.DataFrame, 
                     short_window: int = MOMENTUM_SHORT,
                     long_window: int = MOMENTUM_LONG) -> pd.DataFrame:
    """
    Compute momentum indicators.
    
    Economic Context:
    Momentum measures trend strength and persistence:
    - Positive momentum → Uptrend, bullish sentiment
    - Negative momentum → Downtrend, bearish sentiment
    - Momentum divergence → Potential reversal signal
    
    Multiple timeframes capture:
    - Short-term: Tactical trading signals
    - Long-term: Strategic trend direction
    
    Args:
        df: DataFrame with 'close' column
        short_window: Short-term momentum window
        long_window: Long-term momentum window
        
    Returns:
        DataFrame with momentum columns added
    """
    df = df.copy()
    
    # Short-term momentum (% change over N days)
    df['momentum_short'] = df['close'].pct_change(periods=short_window)
    
    # Long-term momentum
    df['momentum_long'] = df['close'].pct_change(periods=long_window)
    
    return df


def compute_moving_averages(df: pd.DataFrame,
                            short_window: int = MA_SHORT,
                            long_window: int = MA_LONG) -> pd.DataFrame:
    """
    Compute simple moving averages.
    
    Economic Context:
    Moving averages smooth price action to identify trends:
    - Price > MA → Uptrend
    - Price < MA → Downtrend
    - MA crossovers → Trend reversals
    
    Common strategies:
    - Golden Cross: 50-day MA crosses above 200-day MA (bullish)
    - Death Cross: 50-day MA crosses below 200-day MA (bearish)
    
    Args:
        df: DataFrame with 'close' column
        short_window: Short MA window (e.g., 50 days)
        long_window: Long MA window (e.g., 200 days)
        
    Returns:
        DataFrame with MA columns added
    """
    df = df.copy()
    
    df['ma_50'] = df['close'].rolling(window=short_window).mean()
    df['ma_200'] = df['close'].rolling(window=long_window).mean()
    
    return df


def compute_forward_slope(conn) -> pd.DataFrame:
    """
    Compute forward curve slope from futures contracts.
    
    Economic Context:
    The forward curve slope indicates supply-demand balance:
    
    Contango (positive slope):
    - Future prices > Spot price
    - Indicates adequate supply, storage costs
    - Normal market structure
    
    Backwardation (negative slope):
    - Future prices < Spot price
    - Indicates tight supply, immediate demand
    - Bullish signal for physical commodity
    
    Args:
        conn: DuckDB connection
        
    Returns:
        DataFrame with date and forward_slope columns
    """
    logger.info("Computing forward curve slope...")
    
    # Get spot and 12M contract prices
    query = """
        SELECT 
            s.date,
            s.close as spot_price,
            f.close as forward_12m_price
        FROM 
            (SELECT date, close FROM forward_curve WHERE contract = 'spot') s
        JOIN 
            (SELECT date, close FROM forward_curve WHERE contract = '12M') f
        ON s.date = f.date
        ORDER BY s.date
    """
    
    df = conn.execute(query).df()
    
    # Calculate slope as percentage difference
    df['forward_slope'] = (df['forward_12m_price'] - df['spot_price']) / df['spot_price'] * 100
    
    return df[['date', 'forward_slope']]


def normalize_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Normalize features for machine learning.
    
    Economic Context:
    Normalization ensures all features contribute equally to clustering:
    - Without normalization, features with larger scales dominate
    - StandardScaler: (x - mean) / std → zero mean, unit variance
    - Preserves relative relationships while making features comparable
    
    Args:
        df: DataFrame with raw features
        
    Returns:
        DataFrame with normalized features added
    """
    df = df.copy()
    
    # Ensure all required features are present
    # MA ratio is dynamic calc, ensure it exists or create it
    if 'ma_ratio' not in df.columns:
        df['ma_ratio'] = df['ma_50'] / df['ma_200']
    
    # Features to normalize - Strictly from config
    features_to_norm = FEATURES_TO_NORMALIZE
    
    # Validate columns exist
    missing_cols = [c for c in features_to_norm if c not in df.columns]
    if missing_cols:
        logger.error(f"Missing columns for normalization: {missing_cols}")
        raise ValueError(f"Missing columns: {missing_cols}")
    
    # Remove rows with NaN in features (due to rolling windows)
    df_clean = df.dropna(subset=features_to_norm)
    
    # Normalize
    scaler = StandardScaler()
    normalized = scaler.fit_transform(df_clean[features_to_norm])
    
    # Add normalized columns with strict naming convention
    norm_columns = [f"{feat}_norm" for feat in features_to_norm]
    
    df_normalized = pd.DataFrame(normalized, columns=norm_columns, index=df_clean.index)
    
    # Combine with original data
    result = pd.concat([df_clean, df_normalized], axis=1)
    
    logger.info(f"Normalized {len(features_to_norm)} features for {len(result)} observations")
    
    return result



def transform_data():
    """
    Complete feature engineering pipeline.
    
    Steps:
    1. Load raw data from DuckDB
    2. Compute financial indicators
    3. Normalize features for ML
    4. Store transformed data back to DuckDB
    """
    logger.info("Starting feature engineering pipeline...")
    
    with get_db_connection() as conn:
        # Load copper prices
        copper_df = conn.execute("""
            SELECT date, close 
            FROM copper_prices 
            ORDER BY date
        """).df()
        
        if copper_df.empty:
            logger.error("No copper data found. Run extract.py first.")
            return False
        
        logger.info(f"Loaded {len(copper_df)} copper price records")
        
        # Load USD Index
        usd_df = conn.execute("""
            SELECT date, close as usd_index
            FROM usd_index
            ORDER BY date
        """).df()
        
        # Compute features
        logger.info("Computing returns...")
        copper_df = compute_returns(copper_df)
        
        logger.info("Computing volatility...")
        copper_df = compute_volatility(copper_df)
        
        logger.info("Computing momentum...")
        copper_df = compute_momentum(copper_df)
        
        logger.info("Computing moving averages...")
        copper_df = compute_moving_averages(copper_df)
        
        # Compute forward curve slope
        forward_slope_df = compute_forward_slope(conn)
        
        # Merge all features
        logger.info("Merging features...")
        features_df = copper_df.merge(forward_slope_df, on='date', how='left')
        features_df = features_df.merge(usd_df, on='date', how='left')
        
        # Normalize features
        logger.info("Normalizing features...")
        features_df = normalize_features(features_df)
        
        # Defensive Check: Ensure all config-defined columns exist
        missing_cols = [col for col in FEATURES_TABLE_COLUMNS if col not in features_df.columns]
        if missing_cols:
            logger.error(f"Transformed dataframe missing expected columns: {missing_cols}")
            raise ValueError(f"Schema Mismatch! Missing: {missing_cols}")
        
        # Store in DuckDB
        logger.info("Storing features in database...")
        conn.execute("DELETE FROM features")
        
        # Explicitly select columns to match schema
        # PK is date, plus FEATURES_TABLE_COLUMNS
        final_cols = ['date'] + FEATURES_TABLE_COLUMNS
        features_df_clean = features_df[final_cols].copy()
        
        # Register for bulk insert
        conn.register("features_df_clean", features_df_clean)

        # Explicit INSERT listing all columns
        col_list_str = ", ".join(final_cols)
        conn.execute(f"""
            INSERT INTO features ({col_list_str})
            SELECT {col_list_str}
            FROM features_df_clean
        """)
        
        conn.unregister("features_df_clean")
        
        # Verify
        result = conn.execute("SELECT COUNT(*) FROM features").fetchone()
        logger.info(f"Stored {result[0]} feature records")
        
        # Show sample statistics
        stats = conn.execute("""
            SELECT 
                AVG(volatility) as avg_vol,
                AVG(momentum_short) as avg_momentum,
                AVG(forward_slope) as avg_slope
            FROM features
        """).df()
        
        logger.info(f"Feature statistics:\n{stats}")
    
    logger.info("Feature engineering completed successfully")
    return True


if __name__ == "__main__":
    # Run transformation when module is executed directly
    logging.basicConfig(level=logging.INFO)
    transform_data()
