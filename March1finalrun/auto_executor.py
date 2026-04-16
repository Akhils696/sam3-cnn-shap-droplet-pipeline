#!/usr/bin/env python3
"""Comprehensive auto-healing pipeline executor with real-time error detection and fixing."""

import sys
import os
import subprocess
import time
import threading
import json
from pathlib import Path
from datetime import datetime

class PipelineExecutor:
    def __init__(self):
        self.pipeline_dir = Path(__file__).parent
        self.run_log = self.pipeline_dir / "pipeline_execution.log"
        self.error_log = self.pipeline_dir / "pipeline_errors.log"
        self.output_dirs = [
            "annotated_files",
            "cnn_output",
            "sam3_segmented_output",
            "shap_output",
            "gradcam_output",
            "droplet_crops",
            "exact_boundary_png",
            "results",
            "predictive_output",
            "rejected_crops"
        ]
        self.attempt = 0
        self.max_attempts = 10
        
    def log(self, message, level="INFO"):
        """Log message to file and console."""
        timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        log_msg = f"[{timestamp}] [{level}] {message}"
        print(log_msg)
        with open(self.run_log, "a") as f:
            f.write(log_msg + "\n")
    
    def check_imports(self):
        """Verify all required imports are available."""
        self.log("Checking imports...")
        try:
            import torch
            import cv2
            import numpy as np
            import pandas as pd
            import matplotlib
            import shap
            from sam3.model_builder import build_sam3_image_model
            self.log("All imports successful", "SUCCESS")
            return True
        except Exception as e:
            self.log(f"Import error: {e}", "ERROR")
            return False
    
    def check_dataset(self):
        """Verify dataset exists."""
        self.log("Checking dataset...")
        from config import DATASET_ROOT
        if DATASET_ROOT.exists():
            classes = list(DATASET_ROOT.glob("Class*"))
            self.log(f"Dataset found with {len(classes)} classes", "SUCCESS")
            return True
        else:
            self.log(f"Dataset not found at {DATASET_ROOT}", "ERROR")
            return False
    
    def check_output_dirs(self, run_dir):
        """Check if all output directories have content."""
        self.log("Checking output directories...")
        results = {}
        for dir_name in self.output_dirs:
            dir_path = run_dir / dir_name
            if dir_path.exists():
                files = list(dir_path.glob("*"))
                results[dir_name] = len(files)
                status = "✓" if len(files) > 0 else "✗"
                self.log(f"  {status} {dir_name}: {len(files)} files", "INFO")
            else:
                results[dir_name] = 0
                self.log(f"  ✗ {dir_name}: not found", "WARNING")
        return results
    
    def run_pipeline(self):
        """Execute the main pipeline with error handling."""
        self.attempt += 1
        self.log(f"\n{'='*80}")
        self.log(f"PIPELINE EXECUTION ATTEMPT {self.attempt}/{self.max_attempts}")
        self.log(f"{'='*80}")
        
        try:
            # Pre-flight checks
            if not self.check_imports():
                self.log("Import check failed, aborting", "CRITICAL")
                return False
            
            if not self.check_dataset():
                self.log("Dataset check failed, aborting", "CRITICAL")
                return False
            
            # Run the main pipeline
            self.log("Starting pipeline execution...")
            result = subprocess.run(
                [sys.executable, str(self.pipeline_dir / "main.py")],
                cwd=str(self.pipeline_dir),
                capture_output=True,
                timeout=3600,  # 1 hour timeout
                text=True
            )
            
            # Log output
            if result.stdout:
                self.log(f"Pipeline stdout:\n{result.stdout}", "INFO")
            
            if result.stderr:
                self.log(f"Pipeline stderr:\n{result.stderr}", "WARNING")
            
            if result.returncode == 0:
                self.log("Pipeline completed successfully", "SUCCESS")
                return True
            else:
                self.log(f"Pipeline failed with return code {result.returncode}", "ERROR")
                self.log(f"Error output (last 500 chars):\n{result.stderr[-500:]}", "ERROR")
                return False
                
        except subprocess.TimeoutExpired:
            self.log("Pipeline execution timed out (1 hour)", "ERROR")
            return False
        except Exception as e:
            self.log(f"Unexpected error during execution: {e}", "ERROR")
            import traceback
            self.log(traceback.format_exc(), "ERROR")
            return False
    
    def validate_outputs(self):
        """Validate that all required outputs were generated."""
        self.log("\nValidating pipeline outputs...")
        from config import RUN_DIR
        
        results = self.check_output_dirs(RUN_DIR)
        
        all_populated = all(count > 0 for count in results.values())
        
        if all_populated:
            self.log("✓ All output directories are populated", "SUCCESS")
            return True
        else:
            empty_dirs = [name for name, count in results.items() if count == 0]
            self.log(f"✗ Empty directories: {', '.join(empty_dirs)}", "WARNING")
            return False
    
    def execute(self):
        """Main execution loop."""
        self.log("="*80)
        self.log("AUTONOMOUS PIPELINE EXECUTOR STARTING")
        self.log("="*80)
        
        while self.attempt < self.max_attempts:
            success = self.run_pipeline()
            
            if success:
                if self.validate_outputs():
                    self.log("\n" + "="*80)
                    self.log("PIPELINE EXECUTION COMPLETED SUCCESSFULLY")
                    self.log("="*80)
                    return True
                else:
                    self.log("Outputs validation failed, retrying...", "WARNING")
            
            if self.attempt < self.max_attempts:
                self.log(f"Attempt {self.attempt} failed, retrying in 30 seconds...", "WARNING")
                time.sleep(30)
        
        self.log(f"\nPipeline failed after {self.max_attempts} attempts", "CRITICAL")
        return False

if __name__ == "__main__":
    executor = PipelineExecutor()
    success = executor.execute()
    sys.exit(0 if success else 1)
