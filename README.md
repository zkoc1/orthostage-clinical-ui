# OrthoStage — Clinical Skeletal Maturation Assessment (CEPH & OPG)

Full-stack clinical decision-support workstation for **3-stage skeletal maturation assessment** from **Lateral Cephalometric (CEPH / SEF)** and **Panoramic (OPG / PAN)** radiographs.

## Workflow
1. **Stage 01 — 3-Region Anatomical ROI Detection:**
   - **CEPH (SEF):** Live `YOLOv8` detection & proportional cropping of **C2, C3, C4** vertebrae + Ref [34] morphometrics.
   - **OPG (PAN):** 3 mandibular dental regions (**Canine #33, 1st Premolar #34, 2nd/3rd Molar #37–38**).
2. **Stage 02 — Multi-Granularity Staging (3-Class · 5-Class · 9-Stage):**
   - **CEPH (SEF V8 — Primary 5-Fold Pipeline):** Global `EfficientNetV2-M` (`288×288`) + Local `DINOv2 ViT-S/14` (`C2/C3/C4`, V5 Tight Letterbox `288×288`) + Gated Vertebra Attention + 46-D Clinical & Ref [34] Metadata MLP + 2× Radiographic TTA across 3 task-specialized 5-fold ensembles:
     - `sef_3c.pt` (**V8-1a** — Same-Sex Feature-SMOTE `Y`-focused + Residual `LatentAdapterHeads` + `0.50·P3 + 0.30·P9→3 + 0.20·P_CORAL`)
     - `sef_5c.pt` (**V8-1b** — Same-Sex Feature-SMOTE 5-class balanced + Residual `LatentAdapterHeads` + `P9→P5`)
     - `sef_9c.pt` (**V7 Kol 2** — Natural distribution, 0 dead classes, CORAL ordinal joint loss → direct `P9`)
   - *(Automatic fallback to local SEF V6 `ConvNeXt-Small + EfficientNetV2-S` weights if V8 `.pt` bundles are not yet placed in `backend/weights/sef/`.)*
   - Outputs simultaneous probabilities for **3-Class (`X, Y, Z`)**, **5-Class (`A–E`)**, and **9-Stage Björk (`PP2= .. RU`)**.

## Model Weights Setup (Shared via Google Drive — Excluded from GitHub due to 100 MB Limit)
Because 5-fold PyTorch checkpoints exceed GitHub's 100 MB file limit, `.pt` files are ignored in `.gitignore`. Download your trained weights from Google Drive and place them as:
- **SEF (CEPH) V8 weights** → `backend/weights/sef/`:
  - `sef_9c.pt` (V7 Kol 2 — 9-stage base + 5 folds)
  - `sef_3c.pt` (V8-1a — 3-class residual adapters)
  - `sef_5c.pt` (V8-1b — 5-class residual adapters)
- **PAN (OPG) V8 weights** → `backend/weights/pan/`:
  - `pan_yolo_best.pt` (`YOLO11m` 3-tooth detector)
  - `pan_9c.pt`, `pan_3c.pt`, `pan_5c.pt`
3. **Stage 03 — Ground Truth Verification:**
   - Matches uploaded Patient ID against the hand–wrist reference Excel sheet (`Exact Match`, `±1 Stage`, or `Diff`) with manual reference fallback for external radiographs.

---

## Quick Start (Windows)
Double-click `start_app.bat`, or run manually:
```bash
# Terminal 1 — FastAPI Backend (Port 8000)
cd backend
pip install -r requirements.txt
python main.py

# Terminal 2 — Vite React Frontend (Port 5173)
cd frontend
npm install
npm run dev
```
Open `http://localhost:5173`.

---

## PAN (Panoramic / OPG) Integration Guide for Zeynep
All panoramic logic is isolated in **`backend/pan_engine.py`** so you can integrate PAN without touching the SEF pipeline or frontend:

1. Place your trained weights and PAN reference Excel into `backend/weights/pan/`:
   - `backend/weights/pan/pan_yolo_best.pt` — YOLO detector for Canine, 1st Premolar, 2nd/3rd Molar
   - `backend/weights/pan/pan_v4_best.pt` — Dual-Stream PAN classifier checkpoint
   - `backend/weights/pan/dataset_MASTER_PAN.xlsx` — Ground truth Excel (`Patient_ID`, `Age_Months`, `Gender`, `Skeletal_Stage_Label_3`, `Skeletal_Stage_Label_5`, `Skeletal_Stage_Label_9`)
2. Update `_ensure_models()` and `analyze()` in `backend/pan_engine.py` to match your exact PAN feature vector dimension and preprocessing transforms.
3. The frontend (`OPG` tab) automatically switches from `PREVIEW` to `OPG · CUDA` once your weights are loaded.
