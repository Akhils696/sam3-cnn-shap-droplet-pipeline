#!/usr/bin/env python3
"""Wait for pipeline completion with real-time progress monitoring."""

import time
from pathlib import Path
from datetime import datetime
import subprocess

def monitor_and_wait(max_wait_seconds=2* 3600):  # 2 hours max
    """Monitor pipeline progress and wait for completion."""
    start_time = time.time()
    pipeline_dir = Path(__file__).parent
    last_file_count = 0
    stale_counter = 0
    
    print(f"[{datetime.now()}] Starting pipeline progress monitor...")
    
    while time.time() - start_time < max_wait_seconds:
        try:
            from config import RUN_DIR
            
            output_dirs = [
                "annotated_files", "cnn_output", "sam3_segmented_output",
                "shap_output", "gradcam_output", "droplet_crops",
                "exact_boundary_png", "results", "predictive_output", "rejected_crops"
            ]
            
            total_files = 0
            dir_status = {}
            for dir_name in output_dirs:
                dir_path = RUN_DIR / dir_name
                if dir_path.exists():
                    files = len(list(dir_path.glob("*")))
                    total_files += files
                    dir_status[dir_name] = files
            
            elapsed = int(time.time() - start_time)
            timestamp = datetime.now().strftime("%H:%M:%S")
            
            # Report every 60 seconds or when there's a change
            if total_files != last_file_count or elapsed % 60 == 0:
                print(f"[{timestamp}] Progress: {total_files:4d} output files generated (Elapsed: {elapsed//60:2d}m {elapsed%60:2d}s)")
                
                # Show which directories have content
                populated = [d for d, c in dir_status.items() if c > 0]
                if populated:
                    print(f"  Populated directories: {', '.join(populated[:5])}" + (f" +{len(populated)-5} more" if len(populated) >5 else ""))
                
                if total_files > 100:
                    print("  ✓ Pipeline appears to be completing successfully!")
                
                last_file_count = total_files
                stale_counter = 0
            else:
                stale_counter += 1
            
            # Check if Python is still running
            try:
                result = subprocess.run(
                    ["tasklist"],
                    capture_output=True,
                    text=True
                )
                if "python.exe" not in result.stdout:
                    print(f"\n[{datetime.now()}] Python processes completed!")
                    break
            except:
                pass
            
            time.sleep(10)
        
        except Exception as e:
            print(f"[{datetime.now()}] Monitor error: {e}")
            time.sleep(10)
    
    print(f"\n[{datetime.now()}] Monitor finished (Total elapsed: {int(time.time() - start_time)}s)")

if __name__ == "__main__":
    import os
    os.chdir(Path(__file__).parent)
    monitor_and_wait()
