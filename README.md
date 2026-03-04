# SAM3 Droplet Pipeline (Code + Final Results)

This repository contains the improved SAM3 + CNN + SHAP droplet analysis pipeline and final output artifacts.

## Included
- `March1finalrun/professional_sam3_droplet_pipeline.py`
  - Main end-to-end pipeline (candidate detection, SAM3 segmentation, CNN filtering, SHAP filtering, D32 outputs)
  - Precision-focused tuning and stricter geometric filtering
  - Individual accepted droplet crop export
- `sam3/sam3/model_builder.py`
- `sam3/sam3/model/decoder.py`
- `sam3/sam3/model/position_encoding.py`
- `sam3/sam3/model/geometry_encoders.py`
- `sam3/sam3/model/sam3_image.py`
  - Local compatibility patches used for running in this environment
- `March1finalrun/final_resultoutput/`
  - Final run artifacts (results tables, visual outputs, model outputs)

## Final Result Summary
From `March1finalrun/final_resultoutput/results/run_summary.json`:
- `device`: `cuda`
- `images`: `1200`
- `droplets`: `41218`
- `classes`: `24`
- `overall_mean_smd`: `15.76123988288306`

## Run (GPU Environment)
Recommended environment: conda env `pytorchgpu`.

```powershell
conda run -n pytorchgpu python March1finalrun/professional_sam3_droplet_pipeline.py
```

## Notes
- This repo intentionally includes final output artifacts for reproducibility.
- Large source datasets are not included.
