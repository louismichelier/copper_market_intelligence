"""
Risk Assessment Module for Copper Market Intelligence Assistant

Converts market regimes into actionable risk signals for traders:
- Maps regimes to risk levels (Low/Medium/High)
- Provides risk level queries for any date
- Generates alerts for regime changes

Economic Logic:
Risk management is paramount in commodities trading:
- EXPANSION → Low Risk: Stable conditions, favorable for long positions
- TRANSITION → Medium Risk: Uncertainty, reduce position size, monitor closely
- STRESS → High Risk: Reduce exposure, increase hedging, defensive positioning

Position sizing and risk limits should adapt to current market regime.
"""

import pandas as pd
from typing import Optional
from src.utils import get_db_connection, get_logger

logger = get_logger(__name__)


# Risk level mapping
REGIME_TO_RISK = {
    'Expansion': 'Low',
    'Transition': 'Medium',
    'Stress': 'High'
}

# Risk scores (for quantitative analysis)
RISK_SCORES = {
    'Low': 1,
    'Medium': 2,
    'High': 3
}


def map_regime_to_risk(regime_name: str) -> tuple:
    """
    Map regime name to risk level and score.
    
    Economic Context:
    - Low Risk (Expansion): Stable growth, low volatility
      → Suitable for larger positions, lower hedging
    - Medium Risk (Transition): Mixed signals, moderate volatility
      → Reduce position size, monitor closely
    - High Risk (Stress): High volatility, negative momentum
      → Defensive positioning, increase hedging, reduce exposure
    
    Args:
        regime_name: Name of market regime
        
    Returns:
        Tuple of (risk_level, risk_score)
    """
    risk_level = REGIME_TO_RISK.get(regime_name, 'Medium')
    risk_score = RISK_SCORES.get(risk_level, 2)
    
    return risk_level, risk_score


def generate_risk_signals():
    """
    Generate risk signals from market regimes.
    
    Steps:
    1. Load regime data from database
    2. Map each regime to risk level
    3. Store risk signals in database
    4. Generate summary statistics
    """
    logger.info("Generating risk signals from market regimes...")
    
    with get_db_connection() as conn:
        # Load regimes
        regimes_df = conn.execute("""
            SELECT 
                date,
                regime_id,
                regime_name,
                confidence
            FROM regimes
            ORDER BY date
        """).df()
        
        if regimes_df.empty:
            logger.error("No regime data found. Run regimes.py first.")
            return False
        
        logger.info(f"Loaded {len(regimes_df)} regime records")
        
        # Map regimes to risk levels
        risk_data = []
        
        for _, row in regimes_df.iterrows():
            risk_level, risk_score = map_regime_to_risk(row['regime_name'])
            
            risk_data.append({
                'date': row['date'],
                'risk_level': risk_level,
                'risk_score': risk_score,
                'regime_name': row['regime_name']
            })
        
        risk_df = pd.DataFrame(risk_data)
        
        # Store in database
        logger.info("Storing risk signals in database...")
        conn.execute("DELETE FROM risk_signals")
        conn.execute("INSERT INTO risk_signals SELECT * FROM risk_df")
        
        # Verify
        result = conn.execute("SELECT COUNT(*) FROM risk_signals").fetchone()
        logger.info(f"Stored {result[0]} risk signal records")
        
        # Show risk distribution
        distribution = conn.execute("""
            SELECT 
                risk_level,
                COUNT(*) as count,
                ROUND(COUNT(*) * 100.0 / SUM(COUNT(*)) OVER (), 2) as percentage
            FROM risk_signals
            GROUP BY risk_level
            ORDER BY MIN(risk_score)
        """).df()
        
        logger.info(f"Risk level distribution:\n{distribution}")
        
        # Identify regime transitions (potential alerts)
        transitions = identify_regime_transitions(conn)
        logger.info(f"Identified {len(transitions)} regime transitions")
    
    logger.info("Risk signal generation completed successfully")
    return True


def identify_regime_transitions(conn) -> pd.DataFrame:
    """
    Identify dates where market regime changed.
    
    Economic Context:
    Regime transitions are critical moments:
    - Expansion → Transition: Early warning of deteriorating conditions
    - Transition → Stress: Risk-off signal, reduce exposure
    - Stress → Transition: Potential recovery, cautious re-entry
    - Transition → Expansion: All-clear signal, increase exposure
    
    Args:
        conn: DuckDB connection
        
    Returns:
        DataFrame with regime transition dates and details
    """
    query = """
        WITH regime_changes AS (
            SELECT 
                date,
                regime_name,
                risk_level,
                LAG(regime_name) OVER (ORDER BY date) as prev_regime,
                LAG(risk_level) OVER (ORDER BY date) as prev_risk_level
            FROM risk_signals
            ORDER BY date
        )
        SELECT 
            date,
            prev_regime,
            regime_name as new_regime,
            prev_risk_level,
            risk_level as new_risk_level
        FROM regime_changes
        WHERE prev_regime IS NOT NULL 
          AND prev_regime != regime_name
        ORDER BY date DESC
        LIMIT 10
    """
    
    transitions = conn.execute(query).df()
    
    return transitions


def get_current_risk_level(date: Optional[str] = None) -> dict:
    """
    Get risk level for a specific date (or most recent if no date provided).
    
    Args:
        date: Date string in YYYY-MM-DD format (optional)
        
    Returns:
        Dictionary with risk information
    """
    with get_db_connection() as conn:
        if date:
            query = """
                SELECT 
                    date,
                    risk_level,
                    risk_score,
                    regime_name
                FROM risk_signals
                WHERE date = ?
            """
            result = conn.execute(query, [date]).df()
        else:
            query = """
                SELECT 
                    date,
                    risk_level,
                    risk_score,
                    regime_name
                FROM risk_signals
                ORDER BY date DESC
                LIMIT 1
            """
            result = conn.execute(query).df()
        
        if result.empty:
            logger.warning(f"No risk data found for date: {date}")
            return {}
        
        return result.iloc[0].to_dict()


def get_risk_history(days: int = 30) -> pd.DataFrame:
    """
    Get risk level history for the last N days.
    
    Args:
        days: Number of days to retrieve
        
    Returns:
        DataFrame with risk history
    """
    with get_db_connection() as conn:
        query = """
            SELECT 
                date,
                risk_level,
                risk_score,
                regime_name
            FROM risk_signals
            ORDER BY date DESC
            LIMIT ?
        """
        
        df = conn.execute(query, [days]).df()
        
        return df.sort_values('date')


def calculate_risk_metrics() -> dict:
    """
    Calculate aggregate risk metrics.
    
    Returns:
        Dictionary with risk metrics
    """
    with get_db_connection() as conn:
        # Average risk score
        avg_risk = conn.execute("""
            SELECT AVG(risk_score) as avg_risk_score
            FROM risk_signals
        """).fetchone()[0]
        
        # Current risk level
        current = get_current_risk_level()
        
        # Days in each risk level
        risk_days = conn.execute("""
            SELECT 
                risk_level,
                COUNT(*) as days
            FROM risk_signals
            GROUP BY risk_level
        """).df()
        
        # Recent trend (last 30 days)
        recent_avg = conn.execute("""
            SELECT AVG(risk_score) as recent_avg_risk
            FROM (
                SELECT risk_score
                FROM risk_signals
                ORDER BY date DESC
                LIMIT 30
            )
        """).fetchone()[0]
        
        metrics = {
            'average_risk_score': round(avg_risk, 2),
            'current_risk_level': current.get('risk_level', 'Unknown'),
            'current_regime': current.get('regime_name', 'Unknown'),
            'recent_30d_avg_risk': round(recent_avg, 2),
            'risk_distribution': risk_days.to_dict('records')
        }
        
        return metrics


if __name__ == "__main__":
    # Run risk signal generation when module is executed directly
    generate_risk_signals()
    
    # Display current risk level
    current = get_current_risk_level()
    logger.info(f"Current risk level: {current}")
    
    # Display risk metrics
    metrics = calculate_risk_metrics()
    logger.info(f"Risk metrics: {metrics}")
