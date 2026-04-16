#!/usr/bin/env python3
"""Generate comprehensive pipeline status report."""

import sys
import os
import subprocess
from pathlib import Path
from datetime import datetime
import json

def generate_status_report():
    """Generate detailed system and pipeline status."""
    
    print("=" * 80)
    print("COMPREHENSIVE PIPELINE STATUS REPORT")
    print("=" * 80)
    print(f"Report generated: {datetime.now()}")
    
    # Check Python processes
    print("\n[1] PROCESS STATUS")
    print("-" * 80)
    try:
        result = subprocess.run(
            ["tasklist", "/FO", "CSV"],
            capture_output=True,
            text=True
        )
        python_count = result.stdout.count("python.exe")
        print(f"Active Python processes: {python_count}")
        if python_count > 0:
            print("Pipeline appears to be running or recently ran")
    except:
        print("Could not determine process status")
    
    # Check configuration
    print("\n[2] PIPELINE CONFIGURATION")
    print("-" * 80)
    try:
        from config import RUN_DIR, DATASET_ROOT, DEVICE
        print(f"RUN_DIR: {RUN_DIR}")
        print(f"DATASET_ROOT: {DATASET_ROOT}")
        print(f"DEVICE: {DEVICE}")
        print(f"RUN_DIR exists: {RUN_DIR.exists()}")
        print(f"DATASET_ROOT exists: {DATASET_ROOT.exists()}")
    except Exception as e:
        print(f"Error importing config: {e}")
    
    # Check output directories
    print("\n[3] OUTPUT DIRECTORY STATUS")
    print("-" * 80)
    try:
        from config import RUN_DIR
        
        output_dirs = [
            "annotated_files", "cnn_output", "sam3_segmented_output",
            "shap_output", "gradcam_output", "droplet_crops",
            "exact_boundary_png", "results", "predictive_output", "rejected_crops"
        ]
        
        summary = {}
        total_files = 0
        for dir_name in output_dirs:
            dir_path = RUN_DIR / dir_name
            if dir_path.exists():
                files = list(dir_path.glob("*"))
                count = len(files)
                summary[dir_name] = count
                total_files += count
                status = "✓" if count > 0 else "✗" 
                print(f"{status} {dir_name:30s}: {count:4d} items")
                if files and count <= 2:
                    for f in files[:2]:
                        print(f"    - {f.name}")
            else:
                print(f"✗ {dir_name:30s}: DIRECTORY NOT FOUND")
                summary[dir_name] = 0
        
        print(f"\nTotal output files: {total_files}")
        
        # Determine completion status
        populated_dirs = sum(1 for c in summary.values() if c > 0)
        total_dirs = len(summary)
        print(f"Populated directories: {populated_dirs}/{total_dirs}")
        
        if total_files > 50:
            print("\n✓ PIPELINE APPEARS TO HAVE COMPLETED SUCCESSFULLY")
        elif total_files > 0:
            print("\n⚠ PIPELINE HAS GENERATED SOME OUTPUT (PARTIAL COMPLETION)")
        else:
            print("\n✗ NO OUTPUT FILES DETECTED (PIPELINE MAY NOT HAVE RUN)")
            
    except Exception as e:
        print(f"Error checking outputs: {e}")
        import traceback
        traceback.print_exc()
    
    # Check log files
    print("\n[4] LOG FILES")
    print("-" * 80)
    pipeline_dir = Path(__file__).parent
    log_files = [
        "pipeline.log",
        "debug_runner.log",
        "pipeline_monitor.log",
        "execution_final.log"
    ]
    
    for log_file in log_files:
        log_path = pipeline_dir / log_file
        if log_path.exists():
            size = log_path.stat().st_size
            print(f"✓ {log_file}: {size:,} bytes")
        else:
            print(f"✗ {log_file}: NOT FOUND")
    
    print("\n" + "=" * 80)
    print("END OF REPORT")
    print("=" * 80)

if __name__ == "__main__":
    os.chdir(Path(__file__).parent)
    generate_status_report()
