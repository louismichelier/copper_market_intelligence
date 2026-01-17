"""
Market Regime Detection Module for Copper Market Intelligence Assistant

Uses unsupervised machine learning to detect market regimes:
- Clusters market conditions into distinct behavioral states
- Maps clusters to economic interpretations
- Provides visualization of regimes over time

Economic Logic:
Rather than predicting prices (unreliable), we identify market regimes:
- EXPANSION: Low volatility, positive momentum, stable growth
- TRANSITION: Mixed signals, moderate volatility, uncertainty
- STRESS: High volatility, negative momentum, risk-off

This allows traders to adapt strategies to current market conditions.
"""

import pandas as pd
import numpy as np
from sklearn.cluster import KMeans
from sklearn.mixture import GaussianMixture
import matplotlib.pyplot as plt
from typing import Tuple, Dict
from src.utils import get_db_connection, get_logger
from src.config import N_REGIMES, NORMALIZED_FEATURES, FEATURES_TO_NORMALIZE

logger = get_logger(__name__)


def load_features_for_clustering(conn) -> Tuple[pd.DataFrame, list]:
    """
    Load normalized features from database for clustering.
    
    Args:
        conn: DuckDB connection
        
    Returns:
        Tuple of (DataFrame with features, list of feature column names)
    """
    logger.info("Loading features for clustering...")
    
    # Select normalized features for ML
    # We use the explicit NORMALIZED_FEATURES from config
    cols_to_select = ", ".join(NORMALIZED_FEATURES)
    
    query = f"""
        SELECT 
            date,
            {cols_to_select}
        FROM features
        WHERE volatility_norm IS NOT NULL
        ORDER BY date
    """
    
    df = conn.execute(query).df()
    
    logger.info(f"Loaded {len(df)} observations with {len(NORMALIZED_FEATURES)} features")
    
    return df, NORMALIZED_FEATURES


def detect_regimes_kmeans(X: np.ndarray, n_clusters: int = N_REGIMES) -> np.ndarray:
    """
    Detect market regimes using KMeans clustering.
    
    Economic Context:
    KMeans partitions the feature space into distinct clusters:
    - Each cluster represents a different market regime
    - Observations in the same cluster have similar characteristics
    - Hard assignment: each day belongs to exactly one regime
    
    Args:
        X: Feature matrix (normalized)
        n_clusters: Number of regimes to detect
        
    Returns:
        Array of cluster labels
    """
    logger.info(f"Running KMeans clustering with {n_clusters} clusters...")
    
    kmeans = KMeans(
        n_clusters=n_clusters,
        random_state=42,
        n_init=10,
        max_iter=300
    )
    
    labels = kmeans.fit_predict(X)
    
    logger.info(f"Clustering complete. Inertia: {kmeans.inertia_:.2f}")
    
    return labels


def detect_regimes_gmm(X: np.ndarray, n_components: int = N_REGIMES) -> Tuple[np.ndarray, np.ndarray]:
    """
    Detect market regimes using Gaussian Mixture Model.
    
    Economic Context:
    GMM provides probabilistic cluster assignment:
    - Soft assignment: each day has probability of belonging to each regime
    - Better captures uncertainty and regime transitions
    - More flexible than KMeans (allows elliptical clusters)
    
    Args:
        X: Feature matrix (normalized)
        n_components: Number of regimes to detect
        
    Returns:
        Tuple of (cluster labels, probability matrix)
    """
    logger.info(f"Running Gaussian Mixture Model with {n_components} components...")
    
    gmm = GaussianMixture(
        n_components=n_components,
        random_state=42,
        covariance_type='full',
        max_iter=200
    )
    
    labels = gmm.fit_predict(X)
    probabilities = gmm.predict_proba(X)
    
    logger.info(f"GMM complete. BIC: {gmm.bic(X):.2f}, AIC: {gmm.aic(X):.2f}")
    
    return labels, probabilities


def interpret_regimes(df: pd.DataFrame, labels: np.ndarray) -> Dict[int, str]:
    """
    Map cluster labels to economic regime interpretations.
    
    Economic Logic:
    Analyze cluster characteristics to assign meaningful names:
    - Low volatility + positive momentum → EXPANSION
    - High volatility + negative momentum → STRESS
    - Mixed signals → TRANSITION
    
    Args:
        df: DataFrame with features and cluster labels
        labels: Array of cluster labels
        
    Returns:
        Dictionary mapping cluster ID to regime name
    """
    logger.info("Interpreting regime clusters...")
    
    df_with_labels = df.copy()
    df_with_labels['cluster'] = labels
    
    # Analyze each cluster's characteristics using NORMALIZED features
    # (Since we are clustering on normalized data, we interpret based on it)
    regime_stats = df_with_labels.groupby('cluster')[NORMALIZED_FEATURES].mean()
    
    logger.info(f"Regime statistics (Normalized):\n{regime_stats}")
    
    # Assign regime names based on characteristics
    regime_map = {}
    
    # Key indicators for interpretation (using _norm suffix)
    vol_col = 'volatility_norm'
    mom_col = 'momentum_short_norm'
    
    median_vol = regime_stats[vol_col].median()
    
    for cluster_id in range(N_REGIMES):
        stats = regime_stats.loc[cluster_id]
        
        # Decision logic for regime naming
        if stats[vol_col] < median_vol:
            if stats[mom_col] > 0:
                regime_map[cluster_id] = 'Expansion'
            else:
                regime_map[cluster_id] = 'Transition'
        else:
            if stats[mom_col] < 0:
                regime_map[cluster_id] = 'Stress'
            else:
                regime_map[cluster_id] = 'Transition'
    
    # Ensure we have all three regime types
    regime_values = list(regime_map.values())
    if 'Expansion' not in regime_values:
        # Assign Expansion to cluster with lowest volatility
        min_vol_cluster = regime_stats[vol_col].idxmin()
        regime_map[min_vol_cluster] = 'Expansion'
    
    if 'Stress' not in regime_values:
        # Assign Stress to cluster with highest volatility
        max_vol_cluster = regime_stats[vol_col].idxmax()
        regime_map[max_vol_cluster] = 'Stress'
    
    # Remaining cluster(s) are Transition
    for cluster_id in range(N_REGIMES):
        if regime_map[cluster_id] not in ['Expansion', 'Stress']:
            regime_map[cluster_id] = 'Transition'
    
    logger.info(f"Regime mapping: {regime_map}")
    
    return regime_map


def detect_regimes(use_gmm: bool = True):
    """
    Complete regime detection pipeline.
    
    Steps:
    1. Load normalized features from database
    2. Run clustering algorithm (KMeans or GMM)
    3. Interpret clusters as economic regimes
    4. Store regime labels in database
    
    Args:
        use_gmm: If True, use Gaussian Mixture Model; else use KMeans
    """
    logger.info("Starting regime detection pipeline...")
    
    with get_db_connection() as conn:
        # Load features
        df, feature_cols = load_features_for_clustering(conn)
        
        if df.empty:
            logger.error("No features found. Run transform.py first.")
            return False
        
        # Prepare feature matrix
        X = df[feature_cols].values
        
        # Detect regimes
        if use_gmm:
            labels, probabilities = detect_regimes_gmm(X)
            # Use max probability as confidence
            confidence = probabilities.max(axis=1)
        else:
            labels = detect_regimes_kmeans(X)
            confidence = np.ones(len(labels))  # KMeans has no confidence measure
        
        # Interpret regimes
        regime_map = interpret_regimes(df, labels)
        
        # Add regime information to dataframe
        df['regime_id'] = labels
        df['regime_name'] = df['regime_id'].map(regime_map)
        df['confidence'] = confidence
        
        # Store in database
        logger.info("Storing regime labels in database...")
        regimes_df = df[['date', 'regime_id', 'regime_name', 'confidence']]
        
        conn.execute("DELETE FROM regimes")
        conn.execute("INSERT INTO regimes SELECT * FROM regimes_df")
        
        # Verify
        result = conn.execute("SELECT COUNT(*) FROM regimes").fetchone()
        logger.info(f"Stored {result[0]} regime records")
        
        # Show regime distribution
        distribution = conn.execute("""
            SELECT 
                regime_name,
                COUNT(*) as count,
                ROUND(COUNT(*) * 100.0 / SUM(COUNT(*)) OVER (), 2) as percentage
            FROM regimes
            GROUP BY regime_name
            ORDER BY count DESC
        """).df()
        
        logger.info(f"Regime distribution:\n{distribution}")
    
    logger.info("Regime detection completed successfully")
    return True


def visualize_regimes(output_path: str = None):
    """
    Visualize copper prices with regime periods color-coded.
    
    Creates a plot showing:
    - Copper price over time
    - Background colors indicating regimes
    - Regime legend
    
    Args:
        output_path: Path to save plot (optional)
    """
    logger.info("Creating regime visualization...")
    
    with get_db_connection() as conn:
        # Load data
        query = """
            SELECT 
                f.date,
                f.close,
                r.regime_name
            FROM features f
            JOIN regimes r ON f.date = r.date
            ORDER BY f.date
        """
        
        df = conn.execute(query).df()
        
        if df.empty:
            logger.error("No data available for visualization")
            return
        
        # Create plot
        fig, ax = plt.subplots(figsize=(14, 7))
        
        # Define regime colors
        regime_colors = {
            'Expansion': 'lightgreen',
            'Transition': 'lightyellow',
            'Stress': 'lightcoral'
        }
        
        # Plot price
        ax.plot(df['date'], df['close'], color='darkblue', linewidth=1.5, label='Copper Price')
        
        # Add regime background colors
        current_regime = df['regime_name'].iloc[0]
        start_idx = 0
        
        for i in range(1, len(df)):
            if df['regime_name'].iloc[i] != current_regime or i == len(df) - 1:
                # Regime changed or end of data
                end_idx = i if i < len(df) - 1 else i + 1
                
                ax.axvspan(
                    df['date'].iloc[start_idx],
                    df['date'].iloc[end_idx - 1],
                    alpha=0.3,
                    color=regime_colors.get(current_regime, 'lightgray'),
                    label=current_regime if current_regime not in ax.get_legend_handles_labels()[1] else ""
                )
                
                current_regime = df['regime_name'].iloc[i]
                start_idx = i
        
        ax.set_xlabel('Date', fontsize=12)
        ax.set_ylabel('Copper Price (USD)', fontsize=12)
        ax.set_title('Copper Market Regimes Over Time', fontsize=14, fontweight='bold')
        ax.legend(loc='best')
        ax.grid(True, alpha=0.3)
        
        plt.tight_layout()
        
        if output_path:
            plt.savefig(output_path, dpi=150, bbox_inches='tight')
            logger.info(f"Saved visualization to {output_path}")
        else:
            plt.show()
        
        plt.close()


if __name__ == "__main__":
    # Run regime detection when module is executed directly
    detect_regimes(use_gmm=True)
    # Optionally create visualization
    # visualize_regimes()
