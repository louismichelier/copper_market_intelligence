"""
Main Pipeline for Copper Market Intelligence Assistant

Orchestrates the complete end-to-end workflow:
1. Data Extraction - Download market data
2. Feature Engineering - Compute financial indicators
3. Regime Detection - Identify market states using ML
4. Risk Assessment - Generate actionable risk signals

Run this script to update the entire system with latest data.
"""

import sys
import argparse
from datetime import datetime
from src.utils import get_logger
from src.extract import store_data_in_db
from src.transform import transform_data
from src.regimes import detect_regimes
from src.risk import generate_risk_signals, get_current_risk_level, calculate_risk_metrics

logger = get_logger(__name__)


def run_pipeline(skip_extract: bool = False):
    """
    Run the complete data pipeline.
    
    Args:
        skip_extract: If True, skip data extraction (use existing data)
    
    Returns:
        True if pipeline completed successfully, False otherwise
    """
    logger.info("=" * 80)
    logger.info("COPPER MARKET INTELLIGENCE ASSISTANT - PIPELINE EXECUTION")
    logger.info(f"Started at: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    logger.info("=" * 80)
    
    try:
        # Step 1: Data Extraction
        if not skip_extract:
            logger.info("\n[STEP 1/4] Data Extraction")
            logger.info("-" * 80)
            success = store_data_in_db()
            if not success:
                logger.error("Data extraction failed. Aborting pipeline.")
                return False
            logger.info("✓ Data extraction completed successfully")
        else:
            logger.info("\n[STEP 1/4] Data Extraction - SKIPPED")
        
        # Step 2: Feature Engineering
        logger.info("\n[STEP 2/4] Feature Engineering")
        logger.info("-" * 80)
        success = transform_data()
        if not success:
            logger.error("Feature engineering failed. Aborting pipeline.")
            return False
        logger.info("✓ Feature engineering completed successfully")
        
        # Step 3: Regime Detection
        logger.info("\n[STEP 3/4] Market Regime Detection")
        logger.info("-" * 80)
        success = detect_regimes(use_gmm=True)
        if not success:
            logger.error("Regime detection failed. Aborting pipeline.")
            return False
        logger.info("✓ Regime detection completed successfully")
        
        # Step 4: Risk Signal Generation
        logger.info("\n[STEP 4/4] Risk Signal Generation")
        logger.info("-" * 80)
        success = generate_risk_signals()
        if not success:
            logger.error("Risk signal generation failed. Aborting pipeline.")
            return False
        logger.info("✓ Risk signal generation completed successfully")
        
        # Summary
        logger.info("\n" + "=" * 80)
        logger.info("PIPELINE EXECUTION COMPLETED SUCCESSFULLY")
        logger.info("=" * 80)
        
        # Display current market status
        logger.info("\nCURRENT MARKET STATUS:")
        logger.info("-" * 80)
        
        current_risk = get_current_risk_level()
        if current_risk:
            logger.info(f"Date: {current_risk.get('date', 'N/A')}")
            logger.info(f"Regime: {current_risk.get('regime_name', 'N/A')}")
            logger.info(f"Risk Level: {current_risk.get('risk_level', 'N/A')}")
            logger.info(f"Risk Score: {current_risk.get('risk_score', 'N/A')}/3")
        
        # Display risk metrics
        logger.info("\nRISK METRICS:")
        logger.info("-" * 80)
        metrics = calculate_risk_metrics()
        logger.info(f"Average Risk Score: {metrics.get('average_risk_score', 'N/A')}/3")
        logger.info(f"Recent 30-Day Avg: {metrics.get('recent_30d_avg_risk', 'N/A')}/3")
        logger.info(f"Current Regime: {metrics.get('current_regime', 'N/A')}")
        logger.info(f"Current Risk Level: {metrics.get('current_risk_level', 'N/A')}")
        
        logger.info("\n" + "=" * 80)
        logger.info(f"Completed at: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
        logger.info("=" * 80)
        
        logger.info("\nNext Steps:")
        logger.info("  1. Launch dashboard: streamlit run app/dashboard.py")
        logger.info("  2. View market regimes and risk signals")
        logger.info("  3. Run scenario analysis")
        
        return True
        
    except Exception as e:
        logger.error(f"Pipeline execution failed with error: {e}", exc_info=True)
        return False


def main():
    """Main entry point with command-line argument parsing."""
    parser = argparse.ArgumentParser(
        description='Copper Market Intelligence Assistant - Data Pipeline',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python main.py                    # Run full pipeline
  python main.py --skip-extract     # Skip data extraction, use existing data
  python main.py --help             # Show this help message
        """
    )
    
    parser.add_argument(
        '--skip-extract',
        action='store_true',
        help='Skip data extraction step (use existing data in database)'
    )
    
    args = parser.parse_args()
    
    # Run pipeline
    success = run_pipeline(skip_extract=args.skip_extract)
    
    # Exit with appropriate code
    sys.exit(0 if success else 1)


if __name__ == "__main__":
    main()
