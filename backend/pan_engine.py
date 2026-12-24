import io
import math
import os
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from PIL import Image
from torchvision import models as tvm
from torchvision import transforms

try:
    import timm
except ImportError:
    timm = None

from sef_engine import (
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
PAN_9C_PATH = PAN_WEIGHTS_DIR / "pan_9c.pt"
PAN_3C_PATH = PAN_WEIGHTS_DIR / "pan_3c.pt"
PAN_5C_PATH = PAN_WEIGHTS_DIR / "pan_5c.pt"
PAN_EXCEL_PATH = PAN_WEIGHTS_DIR / "dataset_MASTER_PAN.xlsx"

# Zero-leakage 14-D dental bounding box geometry statistics computed strictly on Dev train folds (N=2,436)
FOLD_GEOM_STATS: Dict[int, Dict[str, List[float]]] = {
    1: {
        "mean": [0.04387, 0.239923, 5.652582, 0.05284, 0.210549, 4.072784, 0.115376, 0.203441, 1.800202, 0.8556, 0.879694, 2.316421, 0.173955, -0.097762],
        "std": [0.008452, 0.028571, 1.132007, 0.00773, 0.027546, 0.817709, 0.019107, 0.024151, 0.291969, 0.11703, 0.077796, 0.590674, 0.023176, 0.040468],
    },
    2: {
        "mean": [0.043811, 0.240205, 5.670106, 0.052771, 0.210534, 4.074974, 0.115483, 0.204003, 1.802984, 0.857073, 0.878977, 2.328196, 0.174128, -0.097392],
        "std": [0.008447, 0.028933, 1.145144, 0.007598, 0.027525, 0.807822, 0.019019, 0.024397, 0.292228, 0.117244, 0.080076, 0.599932, 0.023287, 0.040522],
    },
    3: {
        "mean": [0.043798, 0.240457, 5.673188, 0.052896, 0.210687, 4.07315, 0.115601, 0.203537, 1.796901, 0.854263, 0.878788, 2.320874, 0.174982, -0.097976],
        "std": [0.008382, 0.02858, 1.131174, 0.007799, 0.027245, 0.820022, 0.018847, 0.023915, 0.291148, 0.116606, 0.080802, 0.590971, 0.016968, 0.040875],
    },
    4: {
        "mean": [0.043941, 0.240335, 5.654106, 0.052955, 0.210288, 4.058808, 0.11546, 0.203661, 1.800575, 0.855094, 0.877595, 2.31649, 0.174505, -0.098258],
        "std": [0.008544, 0.02874, 1.125008, 0.007709, 0.027346, 0.813012, 0.019027, 0.024068, 0.29126, 0.115938, 0.080925, 0.600499, 0.023389, 0.040942],
    },
    5: {
        "mean": [0.043835, 0.239567, 5.652801, 0.052938, 0.210231, 4.062637, 0.115601, 0.203427, 1.796338, 0.856959, 0.880151, 2.329115, 0.174105, -0.097868],
        "std": [0.008491, 0.028812, 1.142596, 0.007782, 0.027446, 0.830287, 0.019171, 0.02436, 0.290663, 0.117747, 0.081232, 0.602283, 0.023349, 0.041516],
    },
}


def _select_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def _softmax_np(logits: np.ndarray) -> np.ndarray:
    x = logits - np.max(logits, axis=1, keepdims=True)
    e = np.exp(x)
    return e / np.clip(np.sum(e, axis=1, keepdims=True), 1e-12, None)


def _sigmoid_np(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(x, -40.0, 40.0)))


def _combine_multitask_probs(logits_3c_np: np.ndarray, logits_9c_np: np.ndarray, logits_coral_np: np.ndarray) -> dict:
    p3 = _softmax_np(logits_3c_np)
    p9 = _softmax_np(logits_9c_np)
    p9to3 = np.stack([np.sum(p9[:, 0:4], axis=1), p9[:, 4], np.sum(p9[:, 5:9], axis=1)], axis=1)
    p_ge = _sigmoid_np(logits_coral_np)
    p_coral3 = np.stack(
        [
            np.clip(1.0 - p_ge[:, 3], 0.0, 1.0),
            np.clip(p_ge[:, 3] - p_ge[:, 4], 0.0, 1.0),
            np.clip(p_ge[:, 4], 0.0, 1.0),
        ],
        axis=1,
    )
    p_coral3 = p_coral3 / np.clip(np.sum(p_coral3, axis=1, keepdims=True), 1e-12, None)
    blend = 0.50 * p3 + 0.30 * p9to3 + 0.20 * p_coral3
    blend = blend / np.clip(np.sum(blend, axis=1, keepdims=True), 1e-12, None)
    return {
        "probs_blend": blend,
        "probs_3c": p3,
        "probs_9to3": p9to3,
        "probs_coral3": p_coral3,
        "probs_9c": p9,
    }


def extract_tight_letterbox_crop(
    pil_img: Image.Image,
    box_norm: Tuple[float, float, float, float],
    cache_size: int = 288,
    final_size: int = 224,
) -> Image.Image:
    """V5 root-preserving tight letterbox crop (0% neighbor overlap, +25% apical margin)."""
    W, H = pil_img.size
    xc, yc, bw, bh = box_norm
    x1 = max(0.0, (xc - 0.56 * bw) * W)
    x2 = min(float(W), (xc + 0.56 * bw) * W)
    y1 = max(0.0, (yc - 0.56 * bh) * H)
    y2 = min(float(H), (yc + 0.65 * bh) * H)

    roi = pil_img.crop((int(round(x1)), int(round(y1)), int(round(max(x1 + 2, x2))), int(round(max(y1 + 2, y2)))))
    rw, rh = roi.size
    scale = float(final_size) / float(max(rw, rh))
    nw = max(1, int(round(rw * scale)))
    nh = max(1, int(round(rh * scale)))
    roi_rs = roi.resize((nw, nh), Image.Resampling.BICUBIC)

    canvas = Image.new("RGB", (cache_size, cache_size), (0, 0, 0))
    ox = (cache_size - nw) // 2
    oy = (cache_size - nh) // 2
    canvas.paste(roi_rs, (ox, oy))
    return canvas


def extract_dental_geometry_14d(boxes_by_cls: Dict[int, Tuple[float, float, float, float]]) -> np.ndarray:
    """Extracts 14-D normalized dental bounding box geometry strictly from detected boxes."""
    vals: List[float] = []
    for c in (0, 1, 2):
        _, _, bw, bh = boxes_by_cls[c]
        vals.extend([bw, bh, bh / max(bw, 1e-4)])
    xc0, yc0, bw0, bh0 = boxes_by_cls[0]
    _, _, bw1, bh1 = boxes_by_cls[1]
    xc2, yc2, bw2, bh2 = boxes_by_cls[2]
    vals.extend(
        [
            bh2 / max(bh0, 1e-4),
            bh1 / max(bh0, 1e-4),
            (bw2 * bh2) / max(bw0 * bh0, 1e-4),
            xc2 - xc0,
            yc2 - yc0,
        ]
    )
    return np.asarray(vals, dtype=np.float32)


def build_tabular_26d(
    age_months: float,
    gender: float,
    geom_vec: np.ndarray,
    age_mean: float,
    age_std: float,
    geom_mean: np.ndarray,
    geom_std: np.ndarray,
) -> np.ndarray:
    """Builds exact 26-D tabular vector matching V7/V8 training preprocessing."""
    a = float((age_months - age_mean) / max(age_std, 1e-6))
    g1 = 1.0 if gender >= 0.5 else 0.0
    g0 = 1.0 - g1
    clin = np.array(
        [
            a, a * a, g0, g1, a * g0, a * g1,
            math.sin(0.5 * a), math.cos(0.5 * a),
            math.sin(1.0 * a), math.cos(1.0 * a),
            math.sin(2.0 * a), math.cos(2.0 * a),
        ],
        dtype=np.float32,
    )
    geom_z = ((geom_vec - geom_mean) / np.maximum(geom_std, 1e-5)).astype(np.float32)
    return np.concatenate([clin, geom_z], axis=0)


class GlobalFullPANBackbone(nn.Module):
    def __init__(self, variant: str = "effnet", pretrained: bool = False):
        super().__init__()
        self.backend = None
        self.resolved_name = ""
        self.embed_dim = 1280

        if variant == "effnet":
            if timm is not None:
                for cand in ["tf_efficientnetv2_m.in21k_ft_in1k", "tf_efficientnetv2_s.in21k_ft_in1k", "tf_efficientnetv2_s"]:
                    try:
                        self.model = timm.create_model(
                            cand, pretrained=pretrained, num_classes=0, global_pool="avg", drop_rate=0.2, drop_path_rate=0.15
                        )
                        self.backend = "timm"
                        self.resolved_name = cand
                        self.embed_dim = int(self.model.num_features)
                        break
                    except Exception:
                        continue
            if self.backend is None:
                tv = tvm.efficientnet_v2_s(weights="DEFAULT" if pretrained else None)
                self.features = tv.features
                self.avgpool = tv.avgpool
                self.flatten = nn.Flatten(1)
                self.backend = "torchvision"
                self.resolved_name = "torchvision_effnet_v2_s"
                self.embed_dim = 1280
        else:
            raise ValueError(f"Unsupported global backbone variant: {variant}")

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.backend == "torchvision":
            return self.flatten(self.avgpool(self.features(x)))
        return self.model(x)


class LocalToothBackbone(nn.Module):
    def __init__(self, variant: str = "dinov2_vit", pretrained: bool = False):
        super().__init__()
        self.backend = None
        self.resolved_name = ""
        self.embed_dim = 384

        cands = ["vit_small_patch14_dinov2.lvd142m", "vit_small_patch16_224.augreg_in21k_ft_in1k", "vit_small_patch16_224"]
        if timm is not None:
            for cand in cands:
                try:
                    kwargs = {"pretrained": pretrained, "num_classes": 0, "drop_path_rate": 0.15}
                    if "dinov2" in cand:
                        kwargs["img_size"] = 224
                        kwargs["dynamic_img_size"] = True
                    m = timm.create_model(cand, **kwargs)
                    with torch.no_grad():
                        out = m(torch.zeros(1, 3, 224, 224))
                    self.model = m
                    self.backend = "timm"
                    self.resolved_name = cand
                    self.embed_dim = int(out.shape[-1])
                    break
                except Exception:
                    continue

        if self.backend is None:
            tv = tvm.vit_b_16(weights="DEFAULT" if pretrained else None)
            tv.heads = nn.Identity()
            self.model = tv
            self.backend = "torchvision"
            self.resolved_name = "torchvision_vit_b_16"
            self.embed_dim = int(tv.hidden_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.model(x)


class GatedToothAttentionPool(nn.Module):
    def __init__(self, dim: int = 256, hidden_dim: int = 64):
        super().__init__()
        self.attn_V = nn.Sequential(nn.Linear(dim, hidden_dim), nn.Tanh())
        self.attn_U = nn.Sequential(nn.Linear(dim, hidden_dim), nn.Sigmoid())
        self.attn_w = nn.Linear(hidden_dim, 1)

    def forward(self, h: torch.Tensor):
        scores = self.attn_w(self.attn_V(h) * self.attn_U(h))
        weights = torch.softmax(scores, dim=1)
        pooled = torch.sum(weights * h, dim=1)
        return pooled, weights.squeeze(-1)


class DualStreamFullPANOrd9Net(nn.Module):
    def __init__(
        self,
        global_variant: str = "effnet",
        local_variant: str = "dinov2_vit",
        tab_dim: int = 26,
        pretrained: bool = False,
    ):
        super().__init__()
        self.global_backbone = GlobalFullPANBackbone(global_variant, pretrained=pretrained)
        self.local_backbone = LocalToothBackbone(local_variant, pretrained=pretrained)

        D = 256
        self.global_proj = nn.Sequential(
            nn.LayerNorm(self.global_backbone.embed_dim), nn.Dropout(0.25),
            nn.Linear(self.global_backbone.embed_dim, D), nn.GELU(), nn.LayerNorm(D),
        )
        self.tooth_proj = nn.Sequential(
            nn.LayerNorm(self.local_backbone.embed_dim), nn.Dropout(0.20),
            nn.Linear(self.local_backbone.embed_dim, D), nn.GELU(), nn.LayerNorm(D),
        )
        self.tooth_type_emb = nn.Embedding(3, D)
        self.gated_pool = GatedToothAttentionPool(dim=D, hidden_dim=64)
        self.local_cat_proj = nn.Sequential(nn.Linear(3 * D, D), nn.LayerNorm(D), nn.GELU())
        self.tab_mlp = nn.Sequential(
            nn.Linear(tab_dim, 128), nn.LayerNorm(128), nn.GELU(), nn.Dropout(0.10),
            nn.Linear(128, 128), nn.LayerNorm(128), nn.GELU(),
        )
        self.fusion = nn.Sequential(
            nn.Linear(D * 3 + 128, 384), nn.LayerNorm(384), nn.GELU(), nn.Dropout(0.30),
            nn.Linear(384, D), nn.LayerNorm(D), nn.GELU(), nn.Dropout(0.20),
        )
        self.head_3c = nn.Linear(D, 3)
        self.head_9c = nn.Linear(D, 9)
        self.head_coral = nn.Linear(D, 8)

    def forward_features(self, vis_fp: torch.Tensor, vis_teeth: torch.Tensor, tab: torch.Tensor):
        B, T, C, H, W = vis_teeth.shape
        f_global = self.global_proj(self.global_backbone(vis_fp))
        f_local = self.tooth_proj(self.local_backbone(vis_teeth.view(B * T, C, H, W))).view(B, T, -1)
        t_ids = torch.arange(T, device=vis_teeth.device).unsqueeze(0).expand(B, T)
        f_local = f_local + self.tooth_type_emb(t_ids)
        f_local_pool, tooth_w = self.gated_pool(f_local)
        f_local_cat = self.local_cat_proj(f_local.reshape(B, -1))
        f_tab = self.tab_mlp(tab)
        fused = self.fusion(torch.cat([f_global, f_local_pool, f_local_cat, f_tab], dim=-1))
        return fused, tooth_w

    def forward_heads(self, fused: torch.Tensor):
        return self.head_3c(fused), self.head_9c(fused), self.head_coral(fused)

    def forward(self, vis_fp: torch.Tensor, vis_teeth: torch.Tensor, tab: torch.Tensor):
        fused, tooth_w = self.forward_features(vis_fp, vis_teeth, tab)
        o3, o9, oc = self.forward_heads(fused)
        return o3, o9, oc, tooth_w


class LatentAdapterHeads(nn.Module):
    """V8 256-D latent residual adapter + classification heads (for V8-1a 3c and V8-1b 5c)."""

    def __init__(self, dim: int = 256, use_adapter: bool = True):
        super().__init__()
        self.use_adapter = use_adapter
        if use_adapter:
            self.res_net = nn.Sequential(
                nn.LayerNorm(dim),
                nn.Dropout(0.25),
                nn.Linear(dim, dim),
                nn.GELU(),
                nn.Dropout(0.20),
                nn.Linear(dim, dim),
            )
        self.head_3c = nn.Linear(dim, 3)
        self.head_9c = nn.Linear(dim, 9)
        self.head_coral = nn.Linear(dim, 8)

    def forward(self, z: torch.Tensor):
        if self.use_adapter:
            z = z + 0.15 * self.res_net(z)
        return self.head_3c(z), self.head_9c(z), self.head_coral(z)


def _cast_state_to_fp32(sd: dict) -> dict:
    return {
        k: (v.float() if isinstance(v, torch.Tensor) and v.is_floating_point() else v)
        for k, v in sd.items()
    }


class PANInferenceEngine:
    """
    Panoramic (OPG) Live Dual-Stream Maturation Engine (Zero-Leakage Locked Test N=428):
      - Step 1 Detection : YOLO11m Fold 2 (Canine #33, 1st Premolar #34, 2nd/3rd Molar #37–38)
                           + V5 Root-Preserving Tight Letterbox ROI (288x288, +25% apical margin)
      - Step 2 Staging   : Single shared 5-Fold V7 Kol 2 Backbone (EffNetV2-M + DINOv2-ViT-S14)
                           * 3-Class (X/Y/Z)      : pan_3c.pt (V8-1a Same-Sex Feature-SMOTE)
                           * 5-Class (A–E, P9->P5): pan_5c.pt (V8-1b Same-Sex Feature-SMOTE)
                           * 9-Class (PP2=..RU)   : pan_9c.pt (V7 Kol 2 5-Fold Heads)
    """

    def __init__(self):
        self.device = _select_device()
        self.gt_index: Dict[str, dict] = {}
        self.yolo_model = None
        self.bundle_9c: Optional[dict] = None
        self.bundle_3c: Optional[dict] = None
        self.bundle_5c: Optional[dict] = None
        self.backbone_net: Optional[DualStreamFullPANOrd9Net] = None
        self.head_3c_net: Optional[LatentAdapterHeads] = None
        self.head_5c_net: Optional[LatentAdapterHeads] = None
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
            except Exception as exc:
                print(f"[PAN] YOLO11m load warning: {exc}")
                self.yolo_model = None

        if PAN_9C_PATH.exists():
            try:
                if timm is None:
                    raise ImportError("Package 'timm' is required for PAN EffNetV2-M + DINOv2-ViT-S14.")
                self.bundle_9c = torch.load(PAN_9C_PATH, map_location="cpu", weights_only=False)
                self.backbone_net = DualStreamFullPANOrd9Net(
                    global_variant="effnet", local_variant="dinov2_vit", tab_dim=26, pretrained=False
                ).to(self.device)
                self.backbone_net.eval()

                if PAN_3C_PATH.exists():
                    self.bundle_3c = torch.load(PAN_3C_PATH, map_location="cpu", weights_only=False)
                    self.head_3c_net = LatentAdapterHeads(dim=256, use_adapter=True).to(self.device)
                    self.head_3c_net.eval()

                if PAN_5C_PATH.exists():
                    self.bundle_5c = torch.load(PAN_5C_PATH, map_location="cpu", weights_only=False)
                    self.head_5c_net = LatentAdapterHeads(dim=256, use_adapter=True).to(self.device)
                    self.head_5c_net.eval()
            except Exception as exc:
                print(f"[PAN] Classification bundle load error: {exc}")
                self.bundle_9c = None
                self.bundle_3c = None
                self.bundle_5c = None
                self.backbone_net = None
                self.head_3c_net = None
                self.head_5c_net = None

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
            "source": "dataset_MASTER_PAN.xlsx (Locked Test Age/Sex only)",
        }

    def status(self) -> dict:
        has_9c = PAN_9C_PATH.exists()
        has_3c = PAN_3C_PATH.exists()
        has_5c = PAN_5C_PATH.exists()
        ready = has_9c and (timm is not None)
        if ready and has_3c and has_5c:
            mode = "Live Model (pan_3c + pan_5c + pan_9c)"
        elif ready:
            mode = "Live Model (pan_9c active; missing pan_3c/pan_5c fallback)"
        else:
            mode = "Preview Mode (Place pan_9c.pt / pan_3c.pt / pan_5c.pt under backend/weights/pan/)"
        return {
            "modality": "PAN",
            "ready": ready,
            "device": str(self.device),
            "yolo_ready": PAN_YOLO_PATH.exists(),
            "weights_9c_ready": has_9c,
            "weights_3c_ready": has_3c,
            "weights_5c_ready": has_5c,
            "timm_ready": timm is not None,
            "weights_dir": str(PAN_WEIGHTS_DIR),
            "gt_records": len(self.gt_index),
            "mode": mode,
        }

    def _detect_dental_regions(
        self, pil_img: Image.Image
    ) -> Tuple[List[dict], Dict[int, Tuple[float, float, float, float]], str]:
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
                det_source = "YOLO11m Fold 2 Live Detection (Canine, 1st Premolar, 2nd/3rd Molar)"
            elif len(detected) > 0:
                det_source = f"YOLO11m Partial Detection ({len(detected)}/3 teeth detected; template fallback)"

        boxes_by_cls: Dict[int, Tuple[float, float, float, float]] = {}
        regions: List[dict] = []
        for cid, label, subtitle, default_box in specs:
            xc, yc, bw, bh, conf = detected.get(cid, (*default_box, 0.0))
            boxes_by_cls[cid] = (xc, yc, bw, bh)

            lb_288 = extract_tight_letterbox_crop(pil_img, (xc, yc, bw, bh), cache_size=288, final_size=224)
            off = (288 - 224) // 2
            preview_crop = lb_288.crop((off, off, off + 224, off + 224))

            x1 = max(0, int(round((xc - 0.56 * bw) * W)))
            y1 = max(0, int(round((yc - 0.56 * bh) * H)))
            x2 = min(W, int(round((xc + 0.56 * bw) * W)))
            y2 = min(H, int(round((yc + 0.65 * bh) * H)))
            gray = np.array(preview_crop.convert("L"), dtype=np.float32)
            contrast = float(np.std(gray) / 255.0)

            regions.append(
                {
                    "id": f"pan_{cid}",
                    "label": label,
                    "subtitle": subtitle,
                    "confidence": round(float(conf), 3) if conf > 0 else None,
                    "bbox_norm": {
                        "x1": round(max(0.0, xc - bw / 2.0), 4),
                        "y1": round(max(0.0, yc - bh / 2.0), 4),
                        "x2": round(min(1.0, xc + bw / 2.0), 4),
                        "y2": round(min(1.0, yc + bh / 2.0), 4),
                    },
                    "crop_size": f"{max(8, x2 - x1)}×{max(8, y2 - y1)} px (V5 Letterbox)",
                    "image_b64": pil_to_base64_jpeg(preview_crop),
                    "letterbox_288": lb_288,
                    "metrics": {
                        "Aspect W/H": round((x2 - x1) / max(1.0, float(y2 - y1)), 2),
                        "Contrast SD": round(contrast, 3),
                    },
                }
            )
        return regions, boxes_by_cls, det_source

    def _prepare_tta_tensors(self, pil_img: Image.Image, regions: List[dict]):
        fp_544 = pil_img.resize((544, 272), Image.Resampling.BICUBIC)
        ox, oy = (544 - 512) // 2, (272 - 256) // 2
        fp_0 = self.eval_tf(fp_544.crop((ox, oy, ox + 512, oy + 256))).unsqueeze(0).to(self.device)
        fp_1 = self.eval_tf(fp_544.resize((512, 256), Image.Resampling.BICUBIC)).unsqueeze(0).to(self.device)

        teeth_0_list, teeth_1_list = [], []
        off0 = (288 - 224) // 2
        off1 = (288 - 240) // 2
        for r in regions:
            lb_288: Image.Image = r["letterbox_288"]
            t0 = lb_288.crop((off0, off0, off0 + 224, off0 + 224))
            t1 = lb_288.crop((off1, off1, off1 + 240, off1 + 240)).resize((224, 224), Image.Resampling.BICUBIC)
            teeth_0_list.append(self.eval_tf(t0))
            teeth_1_list.append(self.eval_tf(t1))

        teeth_0 = torch.stack(teeth_0_list, dim=0).unsqueeze(0).to(self.device)
        teeth_1 = torch.stack(teeth_1_list, dim=0).unsqueeze(0).to(self.device)
        return fp_0, fp_1, teeth_0, teeth_1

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

    @torch.no_grad()
    def _run_blind_inference(
        self, pil_img: Image.Image, age_months: float, gender: int
    ) -> Tuple[List[dict], str, np.ndarray, np.ndarray, np.ndarray, bool, str]:
        """
        STRICTLY BLIND INFERENCE:
        Receives ONLY (pil_img, age_months, gender). NEVER accepts patient_id or any ground-truth label.
        """
        regions, boxes_by_cls, det_source = self._detect_dental_regions(pil_img)

        if self.bundle_9c is None or self.backbone_net is None:
            p3, p5, p9 = self._prior_from_age(age_months)
            return (
                regions,
                det_source,
                p3,
                p5,
                p9,
                False,
                "PAN Preview Pipeline (Place pan_9c.pt / pan_3c.pt / pan_5c.pt under backend/weights/pan/)",
            )

        geom_14d = extract_dental_geometry_14d(boxes_by_cls)
        fp_0, fp_1, teeth_0, teeth_1 = self._prepare_tta_tensors(pil_img, regions)

        p3_folds: List[np.ndarray] = []
        p9_for_5c_folds: List[np.ndarray] = []
        p9_folds: List[np.ndarray] = []
        attn_folds: List[np.ndarray] = []

        folds_9c = self.bundle_9c["folds"]
        folds_3c = self.bundle_3c["folds"] if self.bundle_3c is not None else None
        folds_5c = self.bundle_5c["folds"] if self.bundle_5c is not None else None

        for fold_k in sorted(folds_9c.keys()):
            f9 = folds_9c[fold_k]
            age_mean = float(f9["age_mean"])
            age_std = float(f9["age_std"])
            g_stat = FOLD_GEOM_STATS[int(fold_k)]
            geom_mean = np.asarray(g_stat["mean"], dtype=np.float32)
            geom_std = np.asarray(g_stat["std"], dtype=np.float32)

            tab_np = build_tabular_26d(age_months, float(gender), geom_14d, age_mean, age_std, geom_mean, geom_std)
            tab_t = torch.from_numpy(tab_np).unsqueeze(0).to(self.device)

            self.backbone_net.load_state_dict(_cast_state_to_fp32(f9["model_state_dict"]), strict=True)
            self.backbone_net.eval()

            fused_0, tw_0 = self.backbone_net.forward_features(fp_0, teeth_0, tab_t)
            fused_1, tw_1 = self.backbone_net.forward_features(fp_1, teeth_1, tab_t)
            attn_folds.append((0.5 * (tw_0 + tw_1)).squeeze(0).cpu().numpy())

            # 9-Class (V7 Kol 2 5-Fold EffNetV2+ViT)
            o3_v7_0, o9_v7_0, oc_v7_0 = self.backbone_net.forward_heads(fused_0)
            o3_v7_1, o9_v7_1, oc_v7_1 = self.backbone_net.forward_heads(fused_1)
            comb_v7_0 = _combine_multitask_probs(o3_v7_0.cpu().numpy(), o9_v7_0.cpu().numpy(), oc_v7_0.cpu().numpy())
            comb_v7_1 = _combine_multitask_probs(o3_v7_1.cpu().numpy(), o9_v7_1.cpu().numpy(), oc_v7_1.cpu().numpy())
            p9_v7 = (0.5 * (comb_v7_0["probs_9c"] + comb_v7_1["probs_9c"]))[0]
            p9_folds.append(p9_v7)

            # 3-Class (V8-1a Same-Sex Feature-SMOTE)
            if folds_3c is not None and self.head_3c_net is not None and fold_k in folds_3c:
                self.head_3c_net.load_state_dict(_cast_state_to_fp32(folds_3c[fold_k]["state_dict"]), strict=True)
                self.head_3c_net.eval()
                o3_a0, o9_a0, oc_a0 = self.head_3c_net(fused_0)
                o3_a1, o9_a1, oc_a1 = self.head_3c_net(fused_1)
                ca0 = _combine_multitask_probs(o3_a0.cpu().numpy(), o9_a0.cpu().numpy(), oc_a0.cpu().numpy())
                ca1 = _combine_multitask_probs(o3_a1.cpu().numpy(), o9_a1.cpu().numpy(), oc_a1.cpu().numpy())
                p3_folds.append((0.5 * (ca0["probs_blend"] + ca1["probs_blend"]))[0])
            else:
                p3_folds.append((0.5 * (comb_v7_0["probs_blend"] + comb_v7_1["probs_blend"]))[0])

            # 5-Class (V8-1b Same-Sex Feature-SMOTE -> P9->P5)
            if folds_5c is not None and self.head_5c_net is not None and fold_k in folds_5c:
                self.head_5c_net.load_state_dict(_cast_state_to_fp32(folds_5c[fold_k]["state_dict"]), strict=True)
                self.head_5c_net.eval()
                o3_b0, o9_b0, oc_b0 = self.head_5c_net(fused_0)
                o3_b1, o9_b1, oc_b1 = self.head_5c_net(fused_1)
                cb0 = _combine_multitask_probs(o3_b0.cpu().numpy(), o9_b0.cpu().numpy(), oc_b0.cpu().numpy())
                cb1 = _combine_multitask_probs(o3_b1.cpu().numpy(), o9_b1.cpu().numpy(), oc_b1.cpu().numpy())
                p9_for_5c_folds.append((0.5 * (cb0["probs_9c"] + cb1["probs_9c"]))[0])
            else:
                p9_for_5c_folds.append(p9_v7)

        p3 = np.mean(p3_folds, axis=0)
        p3 = p3 / max(1e-12, float(p3.sum()))

        p9 = np.mean(p9_folds, axis=0)
        p9 = p9 / max(1e-12, float(p9.sum()))

        p9_5c = np.mean(p9_for_5c_folds, axis=0)
        p9_5c = p9_5c / max(1e-12, float(p9_5c.sum()))
        p5 = np.array(
            [p9_5c[0:3].sum(), p9_5c[3], p9_5c[4], p9_5c[5:7].sum(), p9_5c[7:9].sum()],
            dtype=np.float32,
        )
        p5 = p5 / max(1e-12, float(p5.sum()))

        mean_attn = np.mean(attn_folds, axis=0)
        for idx, r in enumerate(regions):
            r["metrics"]["Attention"] = round(float(mean_attn[idx]), 3)

        used_3c = "V8-1a" if folds_3c is not None else "V7"
        used_5c = "V8-1b" if folds_5c is not None else "V7"
        arch_label = (
            f"Dual-Stream 5-Fold EffNetV2-M + DINOv2-ViT-S14 "
            f"(3c: {used_3c} · 5c: {used_5c} · 9c: V7 Kol 2)"
        )
        return regions, det_source, p3, p5, p9, True, arch_label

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

        # STEP A: Pull ONLY age & sex (never ground-truth stage!) before inference
        demo = self.get_demographics_only(inferred_pid) if inferred_pid else None
        used_age = float(age_months) if age_months is not None else (
            float(demo["age_months"]) if demo else 156.0
        )
        used_gender = int(gender) if gender is not None else (
            int(demo["gender"]) if demo else 0
        )

        # STEP B: Strictly blind forward pass (image + age + sex ONLY -> frozen predictions)
        regions, det_source, p3, p5, p9, is_live, arch_label = self._run_blind_inference(
            pil_img, used_age, used_gender
        )
        pred3, pred5, pred9 = int(np.argmax(p3)), int(np.argmax(p5)), int(np.argmax(p9))

        clean_regions = []
        for r in regions:
            item = dict(r)
            item.pop("letterbox_288", None)
            clean_regions.append(item)

        # STEP C (POST-INFERENCE ONLY): Ground-truth lookup purely for Step 3 comparison table
        gt_record = self.gt_index.get(inferred_pid) if inferred_pid else None
        comparison = (
            {
                "found": True,
                "source": "dataset_MASTER_PAN.xlsx (Locked Test Hand–Wrist Reference, Post-Inference Only)",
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
            else {"found": False, "source": "No Locked PAN Test Record Found", "ground_truth": None}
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
                "from_excel": demo is not None and age_months is None,
            },
            "step1_detection": {
                "detector": det_source,
                "original_image_b64": pil_to_base64_jpeg(resize_preserve_aspect(pil_img, 1200)),
                "aspect_ratio": round(W / max(1, H), 4),
                "regions": clean_regions,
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
