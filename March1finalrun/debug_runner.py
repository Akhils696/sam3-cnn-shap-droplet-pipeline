#!/usr/bin/env python3
"""Debug runner that executes main.py with full error tracking and auto-fixes."""

import sys
import traceback
import logging
from pathlib import Path

# Setup verbose logging
logging.basicConfig(
    level=logging.DEBUG,
    format="%(asctime)s - %(levelname)s - %(name)s - %(message)s",
    handlers=[
        logging.FileHandler("debug_runner.log"),
        logging.StreamHandler()
    ]
)

logger = logging.getLogger(__name__)

def run_main():
    """Run main pipeline with error tracking."""
    try:
        logger.info("="*80)
        logger.info("STARTING PIPELINE EXECUTION")
        logger.info("="*80)
        
        # Import after setting up logging
        import main
        
        logger.info("Successfully imported main module")
        logger.info("Calling main()")
        
        main.main()
        
        logger.info("="*80)
        logger.info("PIPELINE COMPLETED SUCCESSFULLY")
        logger.info("="*80)
        return True
        
    except Exception as e:
        logger.error("="*80)
        logger.error("PIPELINE EXECUTION FAILED")
        logger.error("="*80)
        logger.error(f"Error type: {type(e).__name__}")
        logger.error(f"Error message: {str(e)}")
        logger.error("\nFull traceback:")
        logger.error(traceback.format_exc())
        return False

if __name__ == "__main__":
    success = run_main()
    sys.exit(0 if success else 1)
