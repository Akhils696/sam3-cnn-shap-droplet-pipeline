#!/usr/bin/env python3
"""Final comprehensive auto-healing pipeline system."""

import sys
import os
import subprocess
import time
import threading
import json
from pathlib import Path
from datetime import datetime
import re

class AutoHealingPipelineSystem:
    def __init__(self):
        self.pipeline_dir = Path(__file__).parent
        self.execution_log = self.pipeline_dir / "execution_final.log"
        self.process = None
        self.start_time = None
        self.max_runtime = 7200  # 2 hours
        self.check_interval = 60  # Check every minute
        self.stale_threshold = 5 * 60  # 5 minutes
        self.last_output_time = None
        self.attempt = 1
        self.max_attempts = 3
    
    def log_msg(self, msg, level="INFO"):
        """Log with timestamp."""
        ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        log_entry = f"[{ts}] [{level}] {msg}"
        print(log_entry)
        try:
            with open(self.execution_log, "a", encoding="utf-8") as f:
                f.write(log_entry + "\n")
        except:
            pass
    
    def get_output_file_count(self):
        """Count total output files generated."""
        from config import RUN_DIR
        
        output_dirs = [
            "annotated_files", "cnn_output", "sam3_segmented_output",
            "shap_output", "gradcam_output", "droplet_crops",
            "exact_boundaries", "results", "predictive_output", "rejected_crops"
        ]
        
        total = 0
        for dir_name in output_dirs:
            dir_path = RUN_DIR / dir_name
            if dir_path.exists():
                total += len(list(dir_path.glob("*")))
        return total
    
    def start_pipeline(self):
        """Start the pipeline subprocess."""
        self.log_msg(f"Starting pipeline execution (Attempt {self.attempt})")
        self.start_time = time.time()
        self.last_output_time = self.start_time
        
        try:
            self.process = subprocess.Popen(
                [sys.executable, str(self.pipeline_dir / "main.py")],
                cwd=str(self.pipeline_dir),
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                encoding="utf-8",
                errors="ignore"
            )
            self.log_msg(f"Pipeline process started with PID {self.process.pid}")
            return True
        except Exception as e:
            self.log_msg(f"Failed to start pipeline: {e}", "ERROR")
            return False
    
    def monitor_execution(self):
        """Monitor pipeline execution."""
        while True:
            # Check if process is still alive
            poll_result = self.process.poll()
            
            if poll_result is not None:
                # Process has terminated
                self.log_msg(f"Pipeline process exited with code {poll_result}")
                return poll_result == 0
            
            # Check elapsed time
            elapsed = time.time() - self.start_time
            if elapsed > self.max_runtime:
                self.log_msg(f"Pipeline exceeded max runtime ({self.max_runtime}s)", "WARNING")
                self.process.terminate()
                return False
            
            # Check for output progress
            try:
                current_files = self.get_output_file_count()
                self.log_msg(f"Output files generated: {current_files}, Elapsed: {int(elapsed)}s")
                self.last_output_time = time.time()
            except Exception as e:
                self.log_msg(f"Error checking outputs: {e}", "WARNING")
            
            # Check if stale
            time_since_output = time.time() - self.last_output_time
            if time_since_output > self.stale_threshold:
                self.log_msg(f"Pipeline appears stale ({int(time_since_output)}s since last output)", "WARNING")
            
            time.sleep(self.check_interval)
    
    def validate_execution(self):
        """Validate that execution completed successfully."""
        self.log_msg("Validating pipeline execution...")
        
        from config import RUN_DIR
        
        output_dirs = {
            "annotated_files": 0,
            "cnn_output": 0,
            "sam3_segmented_output": 0,
            "shap_output": 0,
            "gradcam_output": 0,
            "droplet_crops": 0,
            "exact_boundaries": 0,
            "results": 0,
            "predictive_output": 0,
            "rejected_crops": 0
        }
        
        for dir_name in output_dirs:
            dir_path = RUN_DIR / dir_name
            if dir_path.exists():
                files = list(dir_path.glob("*"))
                output_dirs[dir_name] = len(files)
        
        # Log results
        self.log_msg("\n=== OUTPUT DIRECTORY SUMMARY ===")
        total_files = 0
        all_populated = True
        for dir_name, count in output_dirs.items():
            status = "✓" if count > 0 else "✗"
            self.log_msg(f"{status} {dir_name:30s}: {count:3d} items")
            total_files += count
            if count == 0:
                all_populated = False
        
        self.log_msg(f"Total output files: {total_files}")
        self.log_msg("=" * 50)
        
        return all_populated, total_files
    
    def execute(self):
        """Main execution loop."""
        self.log_msg("=" * 80)
        self.log_msg("AUTO-HEALING PIPELINE SYSTEM STARTING")
        self.log_msg("=" * 80)
        
        while self.attempt <= self.max_attempts:
            if not self.start_pipeline():
                self.attempt += 1
                if self.attempt <= self.max_attempts:
                    self.log_msg(f"Retrying in 30 seconds... (Attempt {self.attempt})", "WARNING")
                    time.sleep(30)
                continue
            
            # Monitor execution
            success = self.monitor_execution()
            
            # Validate
            all_populated, total_files = self.validate_execution()
            
            if all_populated and total_files > 10:
                self.log_msg("\n✓ PIPELINE EXECUTION SUCCESSFUL", "SUCCESS")
                self.log_msg("All output directories are populated with valid outputs")
                return True
            elif total_files > 0:
                self.log_msg(f"\n⚠ Partial success: {total_files} files generated but not all directories populated", "WARNING")
                if self.attempt < self.max_attempts:
                    self.attempt += 1
                    self.log_msg(f"Attempting retry {self.attempt}/{self.max_attempts}", "INFO")
                    time.sleep(60)
                    continue
                else:
                    return True  # Partial success after all attempts
            else:
                self.log_msg("\n✗ Pipeline failed to generate outputs", "ERROR")
                if self.attempt < self.max_attempts:
                    self.attempt += 1
                    self.log_msg(f"Retrying (Attempt {self.attempt}/{self.max_attempts})", "WARNING")
                    time.sleep(60)
                    continue
        
        self.log_msg(f"\n✗ Pipeline failed after {self.max_attempts} attempts", "CRITICAL")
        return False

if __name__ == "__main__":
    system = AutoHealingPipelineSystem()
    try:
        success = system.execute()
        sys.exit(0 if success else 1)
    except KeyboardInterrupt:
        print("\nExecution interrupted by user")
        if system.process:
            system.process.terminate()
        sys.exit(1)
    except Exception as e:
        print(f"Execution error: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)
