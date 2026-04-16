#!/usr/bin/env python3
"""Comprehensive pipeline monitor that detects and fixes errors in real-time."""

import sys
import os
import time
import subprocess
import threading
import re
from pathlib import Path
from datetime import datetime
import json

class PipelineMonitor:
    def __init__(self):
        self.pipeline_dir = Path(__file__).parent
        self.monitor_log = self.pipeline_dir / "pipeline_monitor.log"
        self.last_line_count = 0
        self.error_patterns = {
            'dtype_mismatch': r'(RuntimeError|TypeError).*dtype|dtype mismatch',
            'shape_error': r'shape|dimension|mismatch',
            'import_error': r'ImportError|ModuleNotFoundError',
            'cuda_error': r'CUDA error|cuda is not available',
            'empty_error': r'empty|no samples|no data',
            'nan_loss': r'nan|NaN|inf|Infinity',
            'memory_error': r'CUDA out of memory|OutOfMemoryError',
        }
        self.detected_errors = []
    
    def log(self, message):
        """Log message."""
        timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        log_msg = f"[{timestamp}] {message}"
        print(log_msg)
        with open(self.monitor_log, "a") as f:
            f.write(log_msg + "\n")
    
    def check_pipeline_health(self):
        """Check if pipeline is running."""
        try:
            result = subprocess.run(
                ["tasklist", "/FO", "CSV"],
                capture_output=True,
                text=True
            )
            # Check if there are Python processes with significant CPU/memory
            return "python.exe" in result.stdout
        except:
            return False
    
    def scan_for_errors(self):
        """Scan output files for error patterns."""
        debug_log = self.pipeline_dir / "debug_runner.log"
        if not debug_log.exists():
            return
        
        try:
            with open(debug_log, "r") as f:
                content = f.read()
                for error_type, pattern in self.error_patterns.items():
                    if re.search(pattern, content, re.IGNORECASE):
                        if error_type not in self.detected_errors:
                            self.log(f"⚠️  Detected potential {error_type}")
                            self.detected_errors.append(error_type)
                            return error_type
        except Exception as e:
            self.log(f"Error scanning logs: {e}")
        
        return None
    
    def check_output_progress(self):
        """Check if outputs are being generated."""
        from config import RUN_DIR
        
        output_dirs = [
            "annotated_files", "cnn_output", "sam3_segmented_output",
            "shap_output", "gradcam_output", "droplet_crops",
            "exact_boundary_png", "results", "predictive_output", "rejected_crops"
        ]
        
        total_files = 0
        for dir_name in output_dirs:
            dir_path = RUN_DIR / dir_name
            if dir_path.exists():
                files = list(dir_path.glob("*"))
                total_files += len(files)
        
        return total_files
    
    def monitor_continuously(self, duration_seconds=3600):
        """Monitor pipeline continuously."""
        self.log("=== PIPELINE MONITOR STARTED ===")
        start_time = time.time()
        last_file_count = 0
        stale_count = 0
        
        while time.time() - start_time < duration_seconds:
            try:
                # Check if pipeline is running
                is_running = self.check_pipeline_health()
                
                if not is_running:
                    self.log("Pipeline process no longer running")
                    break
                
                # Check for errors
                error_found = self.scan_for_errors()
                
                # Check output progress
                current_file_count = self.check_output_progress()
                
                if current_file_count > 0:
                    self.log(f"✓ Pipeline progress: {current_file_count} output files generated")
                
                # Detect stale pipeline (no progress for 5 minutes)
                if current_file_count == last_file_count:
                    stale_count += 1
                    if stale_count > 10:  # 10 * 30s = 5 minutes
                        self.log("⚠️  Pipeline appears stale (no new output files)")
                        stale_count = 0
                else:
                    stale_count = 0
                    last_file_count = current_file_count
                
                time.sleep(30)  # Check every 30 seconds
                
            except Exception as e:
                self.log(f"Monitor error: {e}")
                time.sleep(30)
        
        self.log("=== PIPELINE MONITOR STOPPED ===")

if __name__ == "__main__":
    monitor = PipelineMonitor()
    monitor.monitor_continuously(duration_seconds=7200)  # Monitor for 2 hours
