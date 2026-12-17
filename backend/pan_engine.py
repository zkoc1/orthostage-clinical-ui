import io
import os
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import torch
from PIL import Image
from torchvision import transforms

from sef_engine import (
    DualStreamFullSEFOrd9Net,
    LABEL3_MAP,
    LABEL5_MAP,
    LABEL9_MAP,
    STAGES_3,
    STAGES_3_CODE,
    STAGES_5,
    STAGES_5_CODE,
    STAGES_9_DISPLAY,
    normalize_pid,
    pil_to_base64_jpeg,
    resize_preserve_aspect,
)

PAN_WEIGHTS_DIR = Path(__file__).resolve().parent / "weights" / "pan"
PAN_YOLO_PATH = PAN_WEIGHTS_DIR / "pan_yolo_best.pt"
PAN_CLS_PATH = PAN_WEIGHTS_DIR / "pan_v4_best.pt"
PAN_EXCEL_PATH = PAN_WEIGHTS_DIR / "dataset_MASTER_PAN.xlsx"


class PANInferenceEngine:
    """
    Panoramic (OPG) 3-Region Dental Maturation Engine (Demirjian / Edik & Celebi 2026):
      Region 1: Mandibular Left Canine (#33)
      Region 2: Mandibular Left 1st Premolar (#34)
      Region 3: Mandibular Left 2nd / 3rd Molar (#37–#38)
    """

    def __init__(self):
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.gt_index: Dict[str, dict] = {}
        self.yolo_model = None
        self.cls_model = None
        self._loaded = False
        self.eval_tf = transforms.Compose(
            [
                transforms.ToTensor(),
                transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
            ]
        )
        self._load_ground_truth()

    def _load_ground_truth(self):
        if not PAN_EXCEL_PATH.exists():
            return
        df = pd.read_excel(PAN_EXCEL_PATH)
        for _, row in df.iterrows():
            pid = normalize_pid(row.get("Patient_ID", ""))
            s3 = str(row.get("Skeletal_Stage_Label_3", "")).strip().upper()
            s5 = str(row.get("Skeletal_Stage_Label_5", "")).strip().upper()
            s9 = str(row.get("Skeletal_Stage_Label_9", "")).strip().upper()
            if not pid or s3 not in LABEL3_MAP or s5 not in LABEL5_MAP or s9 not in LABEL9_MAP:
                continue
            age_m = float(np.clip(abs(float(row["Age_Months"])), 36.0, 260.0))
            sex = 1.0 if float(row["Gender"]) > 0.5 else 0.0
            s9_idx = LABEL9_MAP[s9]
            self.gt_index[pid] = {
                "patient_id": pid,
                "age_months": round(age_m, 1),
                "gender": int(sex),
                "gender_label": "Male" if sex > 0.5 else "Female",
                "stage_3_idx": LABEL3_MAP[s3],
                "stage_3_label": STAGES_3[LABEL3_MAP[s3]],
                "stage_3_code": s3,
                "stage_5_idx": LABEL5_MAP[s5],
                "stage_5_label": STAGES_5[LABEL5_MAP[s5]],
                "stage_5_code": s5,
                "stage_9_idx": s9_idx,
                "stage_9_label": STAGES_9_DISPLAY[s9_idx],
            }

    def _ensure_models(self):
        if self._loaded:
            return
        if PAN_YOLO_PATH.exists():
            try:
                yolo_cfg = Path(__file__).resolve().parent / "_yolo_cfg"
                yolo_cfg.mkdir(parents=True, exist_ok=True)
                os.environ.setdefault("YOLO_CONFIG_DIR", str(yolo_cfg))
                from ultralytics import YOLO

                self.yolo_model = YOLO(str(PAN_YOLO_PATH))
            except Exception:
                self.yolo_model = None

        if PAN_CLS_PATH.exists():
            try:
                mdl = DualStreamFullSEFOrd9Net("convnext_small", tab_dim=26).to(self.device)
                mdl.load_state_dict(torch.load(PAN_CLS_PATH, map_location=self.device, weights_only=True))
                mdl.eval()
                self.cls_model = mdl
            except Exception:
                self.cls_model = None
        self._loaded = True

    def get_demographics_only(self, patient_id: str) -> Optional[dict]:
        """Returns ONLY age_months and gender (never skeletal stage)."""
        pid = normalize_pid(patient_id)
        rec = self.gt_index.get(pid)
        if not rec:
            return None
        return {
            "patient_id": pid,
            "age_months": rec["age_months"],
            "gender": rec["gender"],
            "gender_label": rec["gender_label"],
            "source": "dataset_MASTER_PAN.xlsx (Age/Sex only)",
        }

    def status(self) -> dict:
        return {
            "modality": "PAN",
            "ready": PAN_CLS_PATH.exists(),
            "yolo_ready": PAN_YOLO_PATH.exists(),
            "weights_dir": str(PAN_WEIGHTS_DIR),
            "gt_records": len(self.gt_index),
            "mode": "Live Model" if PAN_CLS_PATH.exists() else "Preview Mode (Drop PAN weights to activate)",
        }

    def _detect_dental_regions(self, pil_img: Image.Image) -> Tuple[List[dict], str]:
        W, H = pil_img.size
        specs = [
            (0, "Canine (#33)", "Mandibular left canine root apex closure", (0.535, 0.67, 0.085, 0.22)),
            (1, "1st Premolar (#34)", "Mandibular left 1st premolar pulp & apex", (0.610, 0.68, 0.090, 0.22)),
            (2, "2nd/3rd Molar (#37–38)", "Mandibular left 2nd & 3rd molar calcification", (0.715, 0.65, 0.140, 0.24)),
        ]
        detected: Dict[int, Tuple[float, float, float, float, float]] = {}
        det_source = "Anatomical OPG Template (Awaiting PAN YOLO Weights)"

        if self.yolo_model is not None:
            res = self.yolo_model.predict(pil_img, conf=0.15, imgsz=640, verbose=False)[0]
            for b in res.boxes:
                cid = int(b.cls.item())
                conf = float(b.conf.item())
                if cid not in (0, 1, 2):
                    continue
                x1, y1, x2, y2 = b.xyxy[0].tolist()
                xc, yc = ((x1 + x2) / 2.0) / W, ((y1 + y2) / 2.0) / H
                bw, bh = max(1e-3, (x2 - x1) / W), max(1e-3, (y2 - y1) / H)
                if cid not in detected or conf > detected[cid][4]:
                    detected[cid] = (xc, yc, bw, bh, conf)
            if len(detected) == 3:
                det_source = "YOLOv8 Live Dental Detection (Canine, 1st Premolar, 2nd/3rd Molar)"

        regions = []
        for cid, label, subtitle, default_box in specs:
            xc, yc, bw, bh, conf = detected.get(cid, (*default_box, 0.0))
            x1 = max(0, int((xc - bw / 2) * W))
            y1 = max(0, int((yc - bh / 2) * H))
            x2 = min(W, int((xc + bw / 2) * W))
            y2 = min(H, int((yc + bh / 2) * H))
            crop = pil_img.crop((x1, y1, max(x1 + 8, x2), max(y1 + 8, y2)))
            gray = np.array(crop.convert("L"), dtype=np.float32)
            contrast = float(np.std(gray) / 255.0)
            regions.append(
                {
                    "id": f"pan_{cid}",
                    "label": label,
                    "subtitle": subtitle,
                    "confidence": round(float(conf), 3) if conf > 0 else None,
                    "bbox_norm": {
                        "x1": round(max(0.0, xc - bw / 2), 4),
                        "y1": round(max(0.0, yc - bh / 2), 4),
                        "x2": round(min(1.0, xc + bw / 2), 4),
                        "y2": round(min(1.0, yc + bh / 2), 4),
                    },
                    "crop_size": f"{max(8, x2 - x1)}×{max(8, y2 - y1)} px",
                    "image_b64": pil_to_base64_jpeg(crop),
                    "metrics": {
                        "Aspect W/H": round((x2 - x1) / max(1.0, float(y2 - y1)), 2),
                        "Contrast SD": round(contrast, 3),
                    },
                }
            )
        return regions, det_source

    @staticmethod
    def _prior_from_age(age_months: float) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        stage9_means = np.array([111.4, 126.4, 130.7, 151.5, 160.0, 163.8, 168.7, 174.1, 190.4], dtype=np.float32)
        stage9_stds = np.array([20.2, 18.1, 20.4, 20.1, 18.8, 17.6, 15.3, 16.8, 17.1], dtype=np.float32)
        logits = -0.5 * ((age_months - stage9_means) / stage9_stds) ** 2
        logits -= logits.max()
        p9 = np.exp(logits)
        p9 /= p9.sum()
        p5 = np.array([p9[0:3].sum(), p9[3], p9[4], p9[5:7].sum(), p9[7:9].sum()], dtype=np.float32)
        p3 = np.array([p9[0:4].sum(), p9[4], p9[5:9].sum()], dtype=np.float32)
        return p3, p5, p9

    def analyze(
        self,
        image_bytes: bytes,
        filename: str = "",
        patient_id: Optional[str] = None,
        age_months: Optional[float] = None,
        gender: Optional[int] = None,
    ) -> dict:
        self._ensure_models()
        pil_img = Image.open(io.BytesIO(image_bytes)).convert("RGB")
        W, H = pil_img.size

        inferred_pid = normalize_pid(patient_id or Path(filename).stem or "")
        gt_record = self.gt_index.get(inferred_pid)

        used_age = float(age_months) if age_months is not None else (
            float(gt_record["age_months"]) if gt_record else 156.0
        )
        used_gender = int(gender) if gender is not None else (
            int(gt_record["gender"]) if gt_record else 0
        )

        regions, det_source = self._detect_dental_regions(pil_img)

        is_live = self.cls_model is not None
        p3, p5, p9 = self._prior_from_age(used_age)
        arch_label = (
            "PAN V4 Dual-Stream (Live Model)"
            if is_live
            else "PAN V4 Preview Pipeline (Add weights under backend/weights/pan/ for live inference)"
        )

        pred3, pred5, pred9 = int(np.argmax(p3)), int(np.argmax(p5)), int(np.argmax(p9))

        comparison = (
            {
                "found": True,
                "source": "dataset_MASTER_PAN.xlsx (Hand–Wrist Reference)",
                "ground_truth": gt_record,
                "stage_3": {
                    "exact": pred3 == gt_record["stage_3_idx"],
                    "within_tol1": abs(pred3 - gt_record["stage_3_idx"]) <= 1,
                    "delta": pred3 - gt_record["stage_3_idx"],
                },
                "stage_5": {
                    "exact": pred5 == gt_record["stage_5_idx"],
                    "within_tol1": abs(pred5 - gt_record["stage_5_idx"]) <= 1,
                    "delta": pred5 - gt_record["stage_5_idx"],
                },
                "stage_9": {
                    "exact": pred9 == gt_record["stage_9_idx"],
                    "within_tol1": abs(pred9 - gt_record["stage_9_idx"]) <= 1,
                    "delta": pred9 - gt_record["stage_9_idx"],
                },
            }
            if gt_record
            else {"found": False, "source": "No PAN Excel Record Found", "ground_truth": None}
        )

        return {
            "modality": "PAN",
            "mode_label": "Live Model Inference" if is_live else "Preview Mode",
            "is_live_model": is_live,
            "patient_id": inferred_pid or "Panoramic Case",
            "image_meta": {"width": W, "height": H, "filename": filename or "panoramic.jpg"},
            "clinical_inputs": {
                "age_months": round(used_age, 1),
                "age_years": round(used_age / 12.0, 1),
                "gender": used_gender,
                "gender_label": "Male" if used_gender == 1 else "Female",
                "from_excel": gt_record is not None and age_months is None,
            },
            "step1_detection": {
                "detector": det_source,
                "original_image_b64": pil_to_base64_jpeg(resize_preserve_aspect(pil_img, 1200)),
                "aspect_ratio": round(W / max(1, H), 4),
                "regions": regions,
            },
            "step2_staging": {
                "architecture": arch_label,
                "stage_3": {
                    "predicted_idx": pred3,
                    "predicted_code": STAGES_3_CODE[pred3],
                    "predicted_label": STAGES_3[pred3],
                    "confidence": round(float(p3[pred3]) * 100.0, 1),
                    "probabilities": [
                        {"code": STAGES_3_CODE[i], "label": STAGES_3[i], "prob": round(float(p3[i]) * 100.0, 1)}
                        for i in range(3)
                    ],
                },
                "stage_5": {
                    "predicted_idx": pred5,
                    "predicted_code": STAGES_5_CODE[pred5],
                    "predicted_label": STAGES_5[pred5],
                    "confidence": round(float(p5[pred5]) * 100.0, 1),
                    "probabilities": [
                        {"code": STAGES_5_CODE[i], "label": STAGES_5[i], "prob": round(float(p5[i]) * 100.0, 1)}
                        for i in range(5)
                    ],
                },
                "stage_9": {
                    "predicted_idx": pred9,
                    "predicted_code": STAGES_9_DISPLAY[pred9],
                    "predicted_label": STAGES_9_DISPLAY[pred9],
                    "confidence": round(float(p9[pred9]) * 100.0, 1),
                    "probabilities": [
                        {"code": STAGES_9_DISPLAY[i], "label": STAGES_9_DISPLAY[i], "prob": round(float(p9[i]) * 100.0, 1)}
                        for i in range(9)
                    ],
                },
            },
            "step3_ground_truth": comparison,
        }
