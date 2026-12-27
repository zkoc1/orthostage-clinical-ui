import base64
import io
import math
import os
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image, ImageEnhance
from sklearn.preprocessing import StandardScaler
from torchvision import models, transforms

try:
    import timm
except ImportError:
    timm = None

BACKEND_DIR = Path(__file__).resolve().parent
WORKSPACE_ROOT = Path(__file__).resolve().parents[2]
EXCEL_SEF_PATH = WORKSPACE_ROOT / "dataset_MASTER_SEF.xlsx"
TEST_ONLY_EXCEL_PATH = WORKSPACE_ROOT / "SEF_SADECE_TEST_ZERO_LEAKAGE" / "SEF_SADECE_TEST_300_ZERO_LEAKAGE.xlsx"
RAW_IMG_DIR = WORKSPACE_ROOT / "sefler_resized" / "images"
RAW_LBL_DIR = WORKSPACE_ROOT / "sefler_resized" / "labels"
YOLO_WEIGHTS_PATH = (
    WORKSPACE_ROOT
    / "SEF_PROJECT"
    / "runs"
    / "detect"
    / "models"
    / "detection"
    / "yolo_fold_0_real"
    / "weights"
    / "best.pt"
)
# Primary SEF V8 (EffNetV2-M + DINOv2 ViT-S/14 5-Fold) search directories
V8_WEIGHT_DIRS = [
    BACKEND_DIR / "weights" / "sef",
    WORKSPACE_ROOT / "SEF_V8_Zeynep_Final_5Fold",
]
# Legacy SEF V6 fallback weights
MODEL_A_PATH = WORKSPACE_ROOT / "SEF_V6_Zeynep_Ref34_Sonuclar" / "best_ModelA_ConvNeXtS.pt"
MODEL_B_PATH = WORKSPACE_ROOT / "SEF_V6_Zeynep_Ref34_Sonuclar" / "best_ModelB_EffNetV2S.pt"
TEST_CSV_PATH = WORKSPACE_ROOT / "SEF_V6_Zeynep_Ref34_Sonuclar" / "sef_v6_zeynep_ref34_test_results.csv"
SCALER_CACHE_PATH = BACKEND_DIR / "_sef_tab_scaler_cache.npz"

STAGES_3 = ["X (Pre-peak)", "Y (Peak)", "Z (Post-peak)"]
STAGES_3_CODE = ["X", "Y", "Z"]
STAGES_5 = ["Group A", "Group B", "Group C (Peak)", "Group D", "Group E"]
STAGES_5_CODE = ["A", "B", "C", "D", "E"]
STAGES_9 = ["PP2=", "MP3=", "PİSİ", "S", "MP3 CAP", "DP3U", "PP3U", "MP3U", "RU"]
STAGES_9_DISPLAY = ["PP2=", "MP3=", "Pisi", "S", "MP3 cap", "DP3u", "PP3u", "MP3u", "RU"]

LABEL3_MAP = {"X": 0, "Y": 1, "Z": 2}
LABEL5_MAP = {"A": 0, "B": 1, "C": 2, "D": 3, "E": 4}
LABEL9_MAP = {name: idx for idx, name in enumerate(STAGES_9)}


def normalize_pid(val) -> str:
    if val is None or (isinstance(val, float) and math.isnan(val)):
        return ""
    if isinstance(val, (int, np.integer)):
        return str(int(val))
    if isinstance(val, (float, np.floating)):
        return str(int(val)) if float(val).is_integer() else str(val).strip()
    s = str(val).strip()
    if s.endswith(".0") and s[:-2].isdigit():
        return s[:-2]
    return s


def pil_to_base64_jpeg(pil_img: Image.Image, quality: int = 92) -> str:
    buf = io.BytesIO()
    pil_img.convert("RGB").save(buf, format="JPEG", quality=quality)
    return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode("ascii")


def resize_preserve_aspect(pil_img: Image.Image, max_side: int = 1100) -> Image.Image:
    im = pil_img.convert("RGB").copy()
    if max(im.size) > max_side:
        im.thumbnail((max_side, max_side), Image.BICUBIC)
    return im


def letterbox_rgb(pil_img: Image.Image, target_size: int = 224) -> Image.Image:
    w, h = pil_img.size
    scale = target_size / max(w, h)
    nw, nh = max(1, int(round(w * scale))), max(1, int(round(h * scale)))
    resized = pil_img.resize((nw, nh), Image.BICUBIC)
    canvas = Image.new("RGB", (target_size, target_size), (0, 0, 0))
    canvas.paste(resized, ((target_size - nw) // 2, (target_size - nh) // 2))
    return canvas


def extract_ref34_full_6(crop_rgb: Image.Image) -> List[float]:
    """Kim et al. (2021) [Ref 34] morphometric ratios for a single vertebra crop."""
    gray = cv2.cvtColor(np.array(crop_rgb), cv2.COLOR_RGB2GRAY)
    h, w = gray.shape
    if h < 8 or w < 8:
        return [1.0, 1.0, 0.0, 1.0, 0.0, 0.0]

    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(4, 4)).apply(gray)
    blur = cv2.GaussianBlur(clahe, (5, 5), 0)
    _, mask = cv2.threshold(blur, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return [w / float(h), w / float(h), 0.0, 1.0, 0.0, 0.0]

    cnt = max(contours, key=cv2.contourArea)
    bx, by, bw, bh = cv2.boundingRect(cnt)
    bw = max(bw, 4)
    bh = max(bh, 4)
    sub = mask[by : by + bh, bx : bx + bw]

    top_y = np.zeros(bw, dtype=np.float32)
    bot_y = np.zeros(bw, dtype=np.float32)
    for col in range(bw):
        ys = np.where(sub[:, col] > 0)[0]
        if len(ys) > 0:
            top_y[col] = ys[0]
            bot_y[col] = ys[-1]
        else:
            top_y[col] = 0.0
            bot_y[col] = bh - 1.0

    i_l = max(0, int(0.15 * bw))
    i_r = min(bw - 1, int(0.85 * bw))
    i_m = bw // 2
    yl_b, yr_b = bot_y[i_l], bot_y[i_r]
    yl_t, yr_t = top_y[i_l], top_y[i_r]

    wh_ratio = float(np.clip(bw / float(bh), 0.2, 4.0))
    h_perp = max(
        2.0,
        float(
            np.mean(
                bot_y[max(0, i_m - 2) : min(bw, i_m + 3)]
                - top_y[max(0, i_m - 2) : min(bw, i_m + 3)]
            )
        ),
    )
    w_hperp_ratio = float(np.clip(bw / h_perp, 0.2, 5.0))

    conc_vals = []
    for col in range(i_l, i_r + 1):
        t = (col - i_l) / max(1.0, float(i_r - i_l))
        conc_vals.append((yl_b * (1.0 - t) + yr_b * t) - bot_y[col])
    inf_w = max(2.0, math.hypot(i_r - i_l, yr_b - yl_b))
    concavity_ratio = float(np.clip(max(conc_vals) / inf_w, -0.5, 0.8)) if conc_vals else 0.0

    h_ant = float(np.mean(bot_y[: max(1, int(0.30 * bw))] - top_y[: max(1, int(0.30 * bw))]))
    h_post = float(np.mean(bot_y[min(bw - 1, int(0.70 * bw)) :] - top_y[min(bw - 1, int(0.70 * bw)) :]))
    ant_post = float(np.clip(h_ant / max(1.0, h_post), 0.2, 3.0))

    inf_angle = float(math.atan2(yr_b - yl_b, max(1.0, float(i_r - i_l))))
    sup_angle = float(math.atan2(yr_t - yl_t, max(1.0, float(i_r - i_l))))
    wedge_angle = float(sup_angle - inf_angle)
    return [wh_ratio, w_hperp_ratio, concavity_ratio, ant_post, inf_angle, wedge_angle]


def build_clinical_12(age_months: float, gender: float, age_mean: float, age_std: float) -> np.ndarray:
    a = (float(age_months) - age_mean) / max(1e-6, age_std)
    sex = 1.0 if float(gender) > 0.5 else 0.0
    g0, g1 = (1.0, 0.0) if sex < 0.5 else (0.0, 1.0)
    return np.array(
        [
            a,
            a**2,
            g0,
            g1,
            a * sex,
            math.sin(0.5 * a),
            math.cos(0.5 * a),
            math.sin(1.0 * a),
            math.cos(1.0 * a),
            math.sin(2.0 * a),
            math.cos(2.0 * a),
            float(age_months) / 240.0,
        ],
        dtype=np.float32,
    )


def build_clinical_12_v8(age_months: float, gender: float, age_mean: float, age_std: float) -> np.ndarray:
    """SEF V8 clinical feature vector (exact match with edik_celebi_2026_sef_v8_zeynep_final_5fold.py)."""
    a = (float(age_months) - age_mean) / max(1e-6, age_std)
    sex = 1.0 if float(gender) > 0.5 else 0.0
    g0, g1 = (1.0, 0.0) if sex < 0.5 else (0.0, 1.0)
    age_yr = float(age_months) / 12.0
    phase = 2.0 * math.pi * float(np.clip((age_yr - 8.0) / 10.0, 0.0, 1.0))
    peak_center = 11.5 if sex < 0.5 else 13.5
    peak_gauss = math.exp(-0.5 * ((age_yr - peak_center) / 1.5) ** 2)
    return np.array(
        [
            a,
            a**2,
            a**3,
            g0,
            g1,
            a * g0,
            a * g1,
            math.sin(phase),
            math.cos(phase),
            math.sin(2.0 * phase),
            math.cos(2.0 * phase),
            peak_gauss,
        ],
        dtype=np.float32,
    )


def tta2_pil(pil_img: Image.Image) -> Image.Image:
    """Non-flip radiographic TTA pass: 2% center focus + gentle 1.06x contrast."""
    w, h = pil_img.size
    dx, dy = max(1, int(w * 0.02)), max(1, int(h * 0.02))
    cropped = pil_img.crop((dx, dy, w - dx, h - dy)).resize((w, h), Image.BICUBIC)
    return ImageEnhance.Contrast(cropped).enhance(1.06)


def _create_dinov2_local_backbone():
    if timm is None:
        raise RuntimeError("timm is required to load SEF V8 weights (pip install timm).")
    try:
        m = timm.create_model(
            "vit_small_patch14_dinov2.lvd142m",
            pretrained=False,
            num_classes=0,
            dynamic_img_size=True,
            dynamic_img_pad=True,
        )
        return m, False
    except TypeError:
        try:
            m = timm.create_model(
                "vit_small_patch14_dinov2.lvd142m",
                pretrained=False,
                num_classes=0,
                dynamic_img_size=True,
            )
            return m, True
        except TypeError:
            m = timm.create_model(
                "vit_small_patch14_dinov2.lvd142m",
                pretrained=False,
                num_classes=0,
                img_size=280,
            )
            return m, True


class DualStreamEffNetV2DinoV2Net(nn.Module):
    """SEF V7 Kol 2 / V8 Base: Global EfficientNetV2-M + Local DINOv2 ViT-S/14 + Gated Attention."""

    def __init__(self, tab_dim: int = 46):
        super().__init__()
        if timm is None:
            raise RuntimeError("timm is required for SEF V8 (pip install timm).")
        self.global_net = timm.create_model(
            "tf_efficientnetv2_m.in21k_ft_in1k",
            pretrained=False,
            num_classes=0,
        )
        g_dim = self.global_net.num_features
        self.local_net, self.need_resize_280 = _create_dinov2_local_backbone()
        l_dim = self.local_net.num_features

        self.g_proj = nn.Sequential(
            nn.LayerNorm(g_dim), nn.Dropout(0.25), nn.Linear(g_dim, 256), nn.GELU(), nn.LayerNorm(256)
        )
        self.l_proj = nn.Sequential(
            nn.LayerNorm(l_dim), nn.Dropout(0.20), nn.Linear(l_dim, 256), nn.GELU(), nn.LayerNorm(256)
        )
        self.vert_emb = nn.Embedding(3, 256)
        self.attn_V = nn.Linear(256, 128)
        self.attn_U = nn.Linear(256, 128)
        self.attn_w = nn.Linear(128, 1)
        self.cat_proj = nn.Sequential(nn.Linear(256 * 3, 256), nn.GELU(), nn.LayerNorm(256))
        self.tab_mlp = nn.Sequential(
            nn.Linear(tab_dim, 128),
            nn.LayerNorm(128),
            nn.GELU(),
            nn.Dropout(0.10),
            nn.Linear(128, 128),
            nn.LayerNorm(128),
            nn.GELU(),
        )
        self.fusion = nn.Sequential(
            nn.LayerNorm(896),
            nn.Dropout(0.25),
            nn.Linear(896, 384),
            nn.GELU(),
            nn.LayerNorm(384),
            nn.Dropout(0.20),
            nn.Linear(384, 256),
            nn.GELU(),
            nn.LayerNorm(256),
        )
        self.head_3c = nn.Linear(256, 3)
        self.head_9c = nn.Linear(256, 9)
        self.head_coral = nn.Linear(256, 8)

    def forward(self, x_glob: torch.Tensor, x_rois: torch.Tensor, x_tab: torch.Tensor):
        B = x_glob.size(0)
        f_g = self.g_proj(self.global_net(x_glob))
        rois_flat = x_rois.view(B * 3, x_rois.size(2), x_rois.size(3), x_rois.size(4))
        if self.need_resize_280:
            rois_flat = F.interpolate(rois_flat, size=(280, 280), mode="bilinear", align_corners=False)
        f_l = self.l_proj(self.local_net(rois_flat)).view(B, 3, 256)
        ids = torch.arange(3, device=x_glob.device).unsqueeze(0).expand(B, 3)
        f_l = f_l + self.vert_emb(ids)
        gated = torch.tanh(self.attn_V(f_l)) * torch.sigmoid(self.attn_U(f_l))
        alpha = F.softmax(self.attn_w(gated).squeeze(-1), dim=1)
        f_attn = torch.sum(f_l * alpha.unsqueeze(-1), dim=1)
        f_cat = self.cat_proj(f_l.reshape(B, 768))
        f_tab = self.tab_mlp(x_tab)
        z = self.fusion(torch.cat([f_g, f_attn, f_cat, f_tab], dim=1))
        return self.head_3c(z), self.head_9c(z), self.head_coral(z), z, alpha


class ResidualLatentAdapterHeads(nn.Module):
    """SEF V8-1a (3-class) and V8-1b (5-class) 256-D Residual Latent Adapter Heads."""

    def __init__(self, dim: int = 256, dropout: float = 0.25):
        super().__init__()
        self.adapter = nn.Sequential(
            nn.LayerNorm(dim),
            nn.Linear(dim, dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(dim, dim),
        )
        self.res_scale = nn.Parameter(torch.tensor(0.5))
        self.out_norm = nn.LayerNorm(dim)
        self.head_3c = nn.Linear(dim, 3)
        self.head_9c = nn.Linear(dim, 9)
        self.head_coral = nn.Linear(dim, 8)

    def forward(self, z: torch.Tensor):
        z_ref = self.out_norm(z + self.res_scale * self.adapter(z))
        return self.head_3c(z_ref), self.head_9c(z_ref), self.head_coral(z_ref)


def _find_v8_bundle() -> Tuple[Optional[Path], Optional[Path], Optional[Path]]:
    for d in V8_WEIGHT_DIRS:
        p9 = d / "sef_9c.pt"
        if p9.exists():
            p3 = d / "sef_3c.pt"
            p5 = d / "sef_5c.pt"
            return p9, (p3 if p3.exists() else None), (p5 if p5.exists() else None)
    return None, None, None


class DualStreamFullSEFOrd9Net(nn.Module):
    def __init__(self, backbone_type: str = "convnext_small", tab_dim: int = 46):
        super().__init__()
        if backbone_type == "convnext_small":
            g_b = models.convnext_small(weights=None)
            l_b = models.convnext_small(weights=None)
            dim = 768
        else:
            g_b = models.efficientnet_v2_s(weights=None)
            l_b = models.efficientnet_v2_s(weights=None)
            dim = 1280

        self.g_features = g_b.features
        self.g_avgpool = g_b.avgpool
        self.g_proj = nn.Sequential(
            nn.LayerNorm(dim), nn.Dropout(0.25), nn.Linear(dim, 256), nn.GELU(), nn.LayerNorm(256)
        )

        self.l_features = l_b.features
        self.l_avgpool = l_b.avgpool
        self.l_proj = nn.Sequential(
            nn.LayerNorm(dim), nn.Dropout(0.20), nn.Linear(dim, 256), nn.GELU(), nn.LayerNorm(256)
        )
        self.vert_emb = nn.Embedding(3, 256)
        self.attn_V = nn.Linear(256, 128)
        self.attn_U = nn.Linear(256, 128)
        self.attn_w = nn.Linear(128, 1)
        self.concat_proj = nn.Sequential(nn.Linear(768, 256), nn.LayerNorm(256), nn.GELU())

        self.tab_mlp = nn.Sequential(
            nn.Linear(tab_dim, 128),
            nn.LayerNorm(128),
            nn.GELU(),
            nn.Dropout(0.10),
            nn.Linear(128, 128),
            nn.LayerNorm(128),
            nn.GELU(),
        )
        self.fusion = nn.Sequential(
            nn.Linear(896, 384),
            nn.LayerNorm(384),
            nn.GELU(),
            nn.Dropout(0.30),
            nn.Linear(384, 256),
            nn.LayerNorm(256),
            nn.GELU(),
        )
        self.head_3 = nn.Linear(256, 3)
        self.head_9 = nn.Linear(256, 9)
        self.coral_fc = nn.Linear(256, 1, bias=False)
        self.coral_bias = nn.Parameter(torch.linspace(1.5, -1.5, 8))

    def forward(self, glob_img: torch.Tensor, rois: torch.Tensor, tab: torch.Tensor):
        bsz = glob_img.size(0)
        f_global = self.g_proj(torch.flatten(self.g_avgpool(self.g_features(glob_img)), 1))
        lf = torch.flatten(
            self.l_avgpool(self.l_features(rois.view(bsz * 3, 3, rois.size(3), rois.size(4)))), 1
        )
        f_verts = self.l_proj(lf).view(bsz, 3, 256) + self.vert_emb(
            torch.arange(3, device=glob_img.device).unsqueeze(0).expand(bsz, 3)
        )
        w = F.softmax(self.attn_w(torch.tanh(self.attn_V(f_verts)) * torch.sigmoid(self.attn_U(f_verts))), dim=1)
        f_attn = (w * f_verts).sum(dim=1)
        f_concat = self.concat_proj(f_verts.reshape(bsz, 768))
        z = self.fusion(torch.cat([f_global, f_attn, f_concat, self.tab_mlp(tab)], dim=1))
        return self.head_3(z), self.head_9(z), self.coral_fc(z) + self.coral_bias


def decode_multitask_probs(l3: torch.Tensor, l9: torch.Tensor, l_coral: torch.Tensor):
    p3 = F.softmax(l3.float(), dim=1)
    p9 = F.softmax(l9.float(), dim=1)
    p9_to_3 = torch.stack([p9[:, 0:4].sum(1), p9[:, 4], p9[:, 5:9].sum(1)], dim=1)
    p9_to_5 = torch.stack(
        [p9[:, 0:3].sum(1), p9[:, 3], p9[:, 4], p9[:, 5:7].sum(1), p9[:, 7:9].sum(1)], dim=1
    )
    pc = torch.sigmoid(l_coral.float())
    p_c3 = torch.stack([1.0 - pc[:, 3], torch.clamp(pc[:, 3] - pc[:, 4], min=1e-6), pc[:, 4]], dim=1)
    p_c3 = p_c3 / p_c3.sum(dim=1, keepdim=True)
    return 0.50 * p3 + 0.30 * p9_to_3 + 0.20 * p_c3, p9_to_5, p9


class SEFInferenceEngine:
    def __init__(self):
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.gt_index: Dict[str, dict] = {}
        self.age_mean: float = 156.0
        self.age_std: float = 29.0
        self.tab_mean: Optional[np.ndarray] = None
        self.tab_scale: Optional[np.ndarray] = None

        self.yolo_model = None
        self.v8_ready: bool = False
        self.v8_base_model: Optional[DualStreamEffNetV2DinoV2Net] = None
        self.v8_adapter_model: Optional[ResidualLatentAdapterHeads] = None
        self.v8_folds_9c: List[dict] = []
        self.v8_folds_3c: List[dict] = []
        self.v8_folds_5c: List[dict] = []
        self.v8_mean_mY: float = 1.0
        self.model_a: Optional[DualStreamFullSEFOrd9Net] = None
        self.model_b: Optional[DualStreamFullSEFOrd9Net] = None
        self._models_loaded = False

        self.eval_tf = transforms.Compose(
            [
                transforms.ToTensor(),
                transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
            ]
        )
        self._load_ground_truth()

    def _load_ground_truth(self):
        cache_path = Path(__file__).resolve().parent / "_sef_gt_cache.json"
        df = None
        if EXCEL_SEF_PATH.exists():
            try:
                df = pd.read_excel(EXCEL_SEF_PATH)
            except Exception:
                # Excel file may be open/locked in Microsoft Excel; fall back to CSV or local JSON cache
                df = None

        if df is None and cache_path.exists():
            try:
                import json

                cached = json.loads(cache_path.read_text(encoding="utf-8"))
                self.gt_index = cached.get("gt_index", {})
                self.age_mean = float(cached.get("age_mean", 156.0))
                self.age_std = float(cached.get("age_std", 29.0))
                return
            except Exception:
                pass

        if df is None:
            for csv_cand in [
                WORKSPACE_ROOT / "Eğitilen_Modeller" / "dataset_MASTER.csv",
                TEST_CSV_PATH,
            ]:
                if csv_cand.exists():
                    try:
                        df = pd.read_csv(csv_cand)
                        break
                    except Exception:
                        continue

        if df is None:
            return

        ages = []
        for _, row in df.iterrows():
            pid = normalize_pid(row.get("Patient_ID", ""))
            if not pid:
                continue
            if "Skeletal_Stage_Label_3" in df.columns:
                s3 = str(row.get("Skeletal_Stage_Label_3", "")).strip().upper()
                s5 = str(row.get("Skeletal_Stage_Label_5", "")).strip().upper()
                s9 = str(row.get("Skeletal_Stage_Label_9", "")).strip().upper()
                if s3 not in LABEL3_MAP or s5 not in LABEL5_MAP or s9 not in LABEL9_MAP:
                    continue
                i3, i5, i9 = LABEL3_MAP[s3], LABEL5_MAP[s5], LABEL9_MAP[s9]
            elif "y3" in df.columns and "y5" in df.columns and "y9" in df.columns:
                i3, i5, i9 = int(row["y3"]), int(row["y5"]), int(row["y9"])
                s3, s5 = STAGES_3_CODE[i3], STAGES_5_CODE[i5]
            else:
                continue
            age_m = float(np.clip(abs(float(row["Age_Months"])), 36.0, 260.0))
            sex = 1.0 if float(row["Gender"]) > 0.5 else 0.0
            ages.append(age_m)
            self.gt_index[pid] = {
                "patient_id": pid,
                "age_months": round(age_m, 1),
                "gender": int(sex),
                "gender_label": "Male" if sex > 0.5 else "Female",
                "stage_3_idx": i3,
                "stage_3_label": STAGES_3[i3],
                "stage_3_code": s3,
                "stage_5_idx": i5,
                "stage_5_label": STAGES_5[i5],
                "stage_5_code": s5,
                "stage_9_idx": i9,
                "stage_9_label": STAGES_9_DISPLAY[i9],
            }
        if ages:
            self.age_mean = float(np.mean(ages))
            self.age_std = float(np.std(ages))
        if self.gt_index:
            try:
                import json

                cache_path.write_text(
                    json.dumps(
                        {"gt_index": self.gt_index, "age_mean": self.age_mean, "age_std": self.age_std},
                        ensure_ascii=False,
                    ),
                    encoding="utf-8",
                )
            except Exception:
                pass

    def _ensure_tab_scaler(self):
        if self.tab_mean is not None:
            return
        if SCALER_CACHE_PATH.exists():
            d = np.load(SCALER_CACHE_PATH)
            self.tab_mean = d["mean"]
            self.tab_scale = d["scale"]
            return

        rows = []
        if RAW_IMG_DIR.exists() and RAW_LBL_DIR.exists():
            for pid in list(self.gt_index.keys())[:240]:
                lbl_p = RAW_LBL_DIR / f"{pid}.txt"
                img_p = next((RAW_IMG_DIR / f"{pid}{ext}" for ext in (".jpg", ".jpeg", ".png") if (RAW_IMG_DIR / f"{pid}{ext}").exists()), None)
                if not img_p or not lbl_p.exists():
                    continue
                boxes = self._read_yolo_txt(lbl_p)
                if len(boxes) != 3:
                    continue
                with Image.open(img_p) as im:
                    _, geom_34 = self._crop_and_extract(im.convert("RGB"), boxes)
                gt = self.gt_index[pid]
                clin_12 = build_clinical_12(gt["age_months"], gt["gender"], self.age_mean, self.age_std)
                rows.append(np.concatenate([clin_12, geom_34]))

        if len(rows) >= 20:
            sc = StandardScaler().fit(np.vstack(rows))
            self.tab_mean = sc.mean_.astype(np.float32)
            self.tab_scale = np.where(sc.scale_ < 1e-6, 1.0, sc.scale_).astype(np.float32)
            np.savez(SCALER_CACHE_PATH, mean=self.tab_mean, scale=self.tab_scale)
        else:
            self.tab_mean = np.zeros(46, dtype=np.float32)
            self.tab_scale = np.ones(46, dtype=np.float32)

    def _ensure_models(self):
        if self._models_loaded:
            return
        self._ensure_tab_scaler()

        if YOLO_WEIGHTS_PATH.exists():
            try:
                yolo_cfg = Path(__file__).resolve().parent / "_yolo_cfg"
                yolo_cfg.mkdir(parents=True, exist_ok=True)
                os.environ.setdefault("YOLO_CONFIG_DIR", str(yolo_cfg))
                from ultralytics import YOLO

                self.yolo_model = YOLO(str(YOLO_WEIGHTS_PATH))
            except Exception:
                self.yolo_model = None

        # 1) Primary: SEF V8 5-Fold Bundle (EffNetV2-M + DINOv2 ViT-S/14 + V8-1a/1b Adapters)
        p9, p3, p5 = _find_v8_bundle()
        if p9 is not None and timm is not None:
            try:
                b9 = torch.load(p9, map_location="cpu", weights_only=False)
                folds_9 = b9.get("folds", [b9] if "model_state" in b9 else [])
                if folds_9:
                    tab_dim = int(folds_9[0].get("tab_dim", 46))
                    self.v8_base_model = DualStreamEffNetV2DinoV2Net(tab_dim=tab_dim).to(self.device)
                    self.v8_base_model.eval()
                    self.v8_adapter_model = ResidualLatentAdapterHeads(dim=256).to(self.device)
                    self.v8_adapter_model.eval()
                    self.v8_folds_9c = folds_9
                    if p3 is not None:
                        b3 = torch.load(p3, map_location="cpu", weights_only=False)
                        self.v8_folds_3c = b3.get("folds", [b3] if "adapter_state" in b3 else [])
                        self.v8_mean_mY = float(b3.get("mean_mY_peakopt", 1.0))
                    if p5 is not None:
                        b5 = torch.load(p5, map_location="cpu", weights_only=False)
                        self.v8_folds_5c = b5.get("folds", [b5] if "adapter_state" in b5 else [])
                    self.v8_ready = True
            except Exception as exc:
                print(f"[SEF V8] Load fallback to V6 due to: {exc}")
                self.v8_ready = False

        # 2) Fallback: Local SEF V6 Dual-Backbone Ensemble (ConvNeXt-Small + EfficientNetV2-S)
        if not self.v8_ready:
            if MODEL_A_PATH.exists():
                m_a = DualStreamFullSEFOrd9Net("convnext_small", tab_dim=46).to(self.device)
                m_a.load_state_dict(torch.load(MODEL_A_PATH, map_location=self.device, weights_only=True))
                m_a.eval()
                self.model_a = m_a

            if MODEL_B_PATH.exists():
                m_b = DualStreamFullSEFOrd9Net("efficientnet_v2_s", tab_dim=46).to(self.device)
                m_b.load_state_dict(torch.load(MODEL_B_PATH, map_location=self.device, weights_only=True))
                m_b.eval()
                self.model_b = m_b

        self._models_loaded = True

    @staticmethod
    def _read_yolo_txt(lbl_path: Path) -> Dict[int, Tuple[float, float, float, float, float]]:
        boxes = {}
        with open(lbl_path, "r", encoding="utf-8") as f:
            for line in f:
                parts = line.strip().split()
                if len(parts) < 5:
                    continue
                cid = int(float(parts[0]))
                if cid in (0, 1, 2):
                    xc, yc, bw, bh = map(float, parts[1:5])
                    boxes[cid] = (xc, yc, bw, bh, 1.0)
        return boxes

    def _detect_vertebrae(
        self, pil_img: Image.Image, patient_id: Optional[str]
    ) -> Tuple[Dict[int, Tuple[float, float, float, float, float]], str]:
        W, H = pil_img.size
        boxes: Dict[int, Tuple[float, float, float, float, float]] = {}

        if self.yolo_model is not None:
            res = self.yolo_model.predict(pil_img, conf=0.15, imgsz=640, verbose=False)[0]
            best_by_cls: Dict[int, Tuple[float, float, float, float, float]] = {}
            for b in res.boxes:
                cid = int(b.cls.item())
                conf = float(b.conf.item())
                if cid not in (0, 1, 2):
                    continue
                x1, y1, x2, y2 = b.xyxy[0].tolist()
                xc = ((x1 + x2) / 2.0) / W
                yc = ((y1 + y2) / 2.0) / H
                bw = max(1e-3, (x2 - x1) / W)
                bh = max(1e-3, (y2 - y1) / H)
                if cid not in best_by_cls or conf > best_by_cls[cid][4]:
                    best_by_cls[cid] = (xc, yc, bw, bh, conf)
            if len(best_by_cls) == 3:
                return best_by_cls, "YOLOv8 Live Detection (C2, C3, C4)"
            boxes.update(best_by_cls)

        if patient_id and (RAW_LBL_DIR / f"{patient_id}.txt").exists():
            gt_boxes = self._read_yolo_txt(RAW_LBL_DIR / f"{patient_id}.txt")
            if len(gt_boxes) == 3:
                return gt_boxes, "Verified YOLO ROI Coordinates"

        defaults = {
            0: (0.31, 0.61, 0.11, 0.11, 0.55),
            1: (0.30, 0.72, 0.11, 0.08, 0.55),
            2: (0.29, 0.81, 0.11, 0.08, 0.55),
        }
        for cid in (0, 1, 2):
            if cid not in boxes:
                boxes[cid] = defaults[cid]
        return boxes, "YOLOv8 + Geometric Fallback"

    def _crop_and_extract(
        self, pil_img: Image.Image, boxes: Dict[int, Tuple[float, float, float, float, float]]
    ) -> Tuple[List[dict], np.ndarray]:
        W, H = pil_img.size
        yolo_feats: List[float] = []
        ref34_feats: List[float] = []
        roi_items: List[dict] = []
        names = {0: "C2", 1: "C3", 2: "C4"}
        anatomical_desc = {
            0: "Odontoid process & inferior border concavity",
            1: "Vertebral body morphology (trapezoid / rectangular / square)",
            2: "Aspect ratio & inferior concavity depth",
        }

        for cid in (0, 1, 2):
            xc, yc, bw, bh, conf = boxes[cid]
            pad_w, pad_h = (bw * 0.08, bh * 0.10) if self.v8_ready else (bw * 0.12, bh * 0.12)
            x1 = max(0, int((xc - bw / 2 - pad_w) * W))
            y1 = max(0, int((yc - bh / 2 - pad_h) * H))
            x2 = min(W, int((xc + bw / 2 + pad_w) * W))
            y2 = min(H, int((yc + bh / 2 + pad_h) * H))
            if x2 <= x1:
                x2 = min(W, x1 + 8)
            if y2 <= y1:
                y2 = min(H, y1 + 8)

            crop = pil_img.crop((x1, y1, x2, y2))
            lb_size = 288 if self.v8_ready else 224
            lb_crop = letterbox_rgb(crop, lb_size)
            r34 = extract_ref34_full_6(crop)
            yolo_feats.extend([bw, bh, bh / max(1e-5, bw)])
            ref34_feats.extend(r34)

            roi_items.append(
                {
                    "id": names[cid].lower(),
                    "label": names[cid],
                    "subtitle": anatomical_desc[cid],
                    "confidence": round(float(conf), 3),
                    "bbox_norm": {
                        "x1": round(max(0.0, xc - bw / 2), 4),
                        "y1": round(max(0.0, yc - bh / 2), 4),
                        "x2": round(min(1.0, xc + bw / 2), 4),
                        "y2": round(min(1.0, yc + bh / 2), 4),
                    },
                    "crop_size": f"{x2 - x1}×{y2 - y1} px",
                    "image_b64": pil_to_base64_jpeg(crop),
                    "letterbox_pil": lb_crop,
                    "metrics": {
                        "W/H Ratio": round(r34[0], 2),
                        "Concavity": round(r34[2], 3),
                        "Ant/Post": round(r34[3], 2),
                        "Inf. Angle (°)": round(math.degrees(r34[4]), 1),
                    },
                }
            )

        c2_xc, c2_yc, c2_bw, c2_bh, _ = boxes[0]
        c3_xc, c3_yc, c3_bw, c3_bh, _ = boxes[1]
        c4_xc, c4_yc, c4_bw, c4_bh, _ = boxes[2]
        yolo_feats.extend(
            [
                c3_bw / max(1e-5, c2_bw),
                c4_bw / max(1e-5, c2_bw),
                c3_bh / max(1e-5, c2_bh),
                c4_bh / max(1e-5, c2_bh),
                (c4_bw * c4_bh) / max(1e-6, c3_bw * c3_bh),
            ]
        )
        a23 = math.atan2(c3_yc - c2_yc, c3_xc - c2_xc + 1e-6)
        a34 = math.atan2(c4_yc - c3_yc, c4_xc - c3_xc + 1e-6)
        ref34_feats.extend([float(a34 - a23), float((c4_yc - c3_yc) / max(1e-5, c3_yc - c2_yc))])

        geom_34 = np.nan_to_num(
            np.array(yolo_feats + ref34_feats, dtype=np.float32), nan=0.0, posinf=0.0, neginf=0.0
        )
        return roi_items, geom_34

    def status(self) -> dict:
        p9, p3, p5 = _find_v8_bundle()
        v8_available = p9 is not None and timm is not None
        active_list = []
        if YOLO_WEIGHTS_PATH.exists():
            active_list.append("YOLO (C2/C3/C4)")
        if v8_available:
            active_list.append("SEF V8 Global EfficientNetV2-M + Local DINOv2 ViT-S/14 (5-Fold)")
            if p3 is not None:
                active_list.append("V8-1a 3-Class Residual Adapter (Same-Sex Feature-SMOTE)")
            if p5 is not None:
                active_list.append("V8-1b 5-Class Residual Adapter (Same-Sex Feature-SMOTE)")
        else:
            if MODEL_A_PATH.exists():
                active_list.append("ConvNeXt-Small Dual-Stream (V6 Fallback)")
            if MODEL_B_PATH.exists():
                active_list.append("EfficientNetV2-S Dual-Stream (V6 Fallback)")
        return {
            "modality": "SEF",
            "pipeline_version": "SEF V8 (5-Fold EffNetV2-M + DINOv2)" if v8_available else "SEF V6 Fallback",
            "ready": v8_available or MODEL_A_PATH.exists() or MODEL_B_PATH.exists(),
            "yolo_ready": YOLO_WEIGHTS_PATH.exists(),
            "models": active_list,
            "gt_records": len(self.gt_index),
            "device": str(self.device),
        }

    def list_samples(self, limit: int = 9) -> List[dict]:
        samples = []
        if TEST_CSV_PATH.exists() and RAW_IMG_DIR.exists():
            df_te = pd.read_csv(TEST_CSV_PATH)
            for cls3 in (0, 1, 2):
                sub = df_te[df_te["y3"] == cls3].head(limit // 3)
                for _, row in sub.iterrows():
                    pid = normalize_pid(row["Patient_ID"])
                    gt = self.gt_index.get(pid)
                    if not gt:
                        continue
                    for ext in (".jpg", ".jpeg", ".png"):
                        if (RAW_IMG_DIR / f"{pid}{ext}").exists():
                            samples.append(
                                {
                                    "patient_id": pid,
                                    "filename": f"{pid}{ext}",
                                    "modality": "SEF",
                                    "age_months": gt["age_months"],
                                    "gender_label": gt["gender_label"],
                                    "stage_3": gt["stage_3_code"],
                                    "stage_5": gt["stage_5_code"],
                                    "stage_9": gt["stage_9_label"],
                                }
                            )
                            break
        return samples

    def load_sample_bytes(self, patient_id: str) -> Tuple[bytes, str]:
        pid = normalize_pid(patient_id)
        for ext in (".jpg", ".jpeg", ".png"):
            p = RAW_IMG_DIR / f"{pid}{ext}"
            if p.exists():
                return p.read_bytes(), p.name
        raise FileNotFoundError(f"Sample radiograph not found: {patient_id}")

    def get_demographics_only(self, patient_id: str) -> Optional[dict]:
        """
        ZERO-LEAKAGE DEMOGRAPHICS LOOKUP:
        Returns ONLY chronological age (months) and sex (0/1).
        NEVER accesses or returns any skeletal stage label.
        Prioritizes the locked test-only file (SEF_SADECE_TEST_300_ZERO_LEAKAGE.xlsx).
        """
        pid = normalize_pid(patient_id)
        if not pid:
            return None
        # 1) Prefer locked test-only manifest
        if TEST_ONLY_EXCEL_PATH.exists():
            try:
                if not hasattr(self, "_test_demo_index"):
                    df_t = pd.read_excel(TEST_ONLY_EXCEL_PATH)
                    self._test_demo_index = {}
                    for _, r in df_t.iterrows():
                        p = normalize_pid(r.get("Patient_ID", ""))
                        g_raw = str(r.get("Gender", "")).strip().lower()
                        g_int = 1 if g_raw in ("male", "1", "1.0", "erkek", "m") else 0
                        self._test_demo_index[p] = {
                            "patient_id": p,
                            "age_months": round(float(r["Age_Months"]), 1),
                            "gender": g_int,
                            "gender_label": "Male" if g_int == 1 else "Female",
                            "source": "SEF_SADECE_TEST_300_ZERO_LEAKAGE.xlsx",
                        }
                if pid in self._test_demo_index:
                    return dict(self._test_demo_index[pid])
            except Exception:
                pass
        # 2) Fallback demographics-only fields (age & sex ONLY, never stage)
        rec = self.gt_index.get(pid)
        if rec:
            return {
                "patient_id": pid,
                "age_months": rec["age_months"],
                "gender": rec["gender"],
                "gender_label": rec["gender_label"],
                "source": "Registry (Age/Sex only)",
            }
        return None

    def _run_blind_inference_v8(
        self,
        pil_img: Image.Image,
        roi_items: List[dict],
        geom_34: np.ndarray,
        age_months: float,
        gender: int,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, List[str]]:
        """SEF V8 5-Fold Ensemble + 2x Non-Flip Radiographic TTA (EffNetV2-M + DINOv2 ViT-S/14)."""
        g_pil_1 = letterbox_rgb(pil_img, 288)
        g_pil_2 = tta2_pil(g_pil_1)
        g_t1 = self.eval_tf(g_pil_1).unsqueeze(0).to(self.device)
        g_t2 = self.eval_tf(g_pil_2).unsqueeze(0).to(self.device)

        r_pils_1 = [item["letterbox_pil"] for item in roi_items]
        r_pils_2 = [tta2_pil(im) for im in r_pils_1]
        r_t1 = torch.stack([self.eval_tf(im) for im in r_pils_1], dim=0).unsqueeze(0).to(self.device)
        r_t2 = torch.stack([self.eval_tf(im) for im in r_pils_2], dim=0).unsqueeze(0).to(self.device)

        p3_folds, p5_folds, p9_folds = [], [], []
        n_folds = len(self.v8_folds_9c)

        for f_idx in range(n_folds):
            ck9 = self.v8_folds_9c[f_idx]
            sc = ck9.get("scaler", {})
            a_mean = float(sc.get("age_mean", self.age_mean))
            a_std = float(sc.get("age_std", self.age_std))
            t_mean = np.asarray(sc.get("mean_", self.tab_mean), dtype=np.float32)
            t_scale = np.asarray(sc.get("scale_", self.tab_scale), dtype=np.float32)
            t_scale = np.where(t_scale < 1e-6, 1.0, t_scale)

            clin_12 = build_clinical_12_v8(age_months, gender, a_mean, a_std)
            tab_raw = np.concatenate([clin_12, geom_34]).astype(np.float32)
            tab_t = torch.tensor((tab_raw - t_mean) / t_scale, dtype=torch.float32, device=self.device).unsqueeze(0)

            self.v8_base_model.load_state_dict(ck9["model_state"])
            self.v8_base_model.eval()
            l3_1, l9_1, lc_1, z1, _ = self.v8_base_model(g_t1, r_t1, tab_t)
            l3_2, l9_2, lc_2, z2, _ = self.v8_base_model(g_t2, r_t2, tab_t)
            z_tta = 0.5 * (z1 + z2)

            # 9-Class (V7 Kol 2 — direct P9)
            p3_base_1, p5_base_1, p9_1 = decode_multitask_probs(l3_1, l9_1, lc_1)
            p3_base_2, p5_base_2, p9_2 = decode_multitask_probs(l3_2, l9_2, lc_2)
            p9_f = (0.5 * (p9_1 + p9_2)).squeeze(0).cpu().numpy()
            p9_folds.append(p9_f)

            # 3-Class (V8-1a Residual LatentAdapterHeads + 0.50*P3 + 0.30*P9->3 + 0.20*PCORAL)
            if f_idx < len(self.v8_folds_3c):
                self.v8_adapter_model.load_state_dict(self.v8_folds_3c[f_idx]["adapter_state"])
                self.v8_adapter_model.eval()
                al3, al9, alc = self.v8_adapter_model(z_tta)
                p3_a, _, _ = decode_multitask_probs(al3, al9, alc)
                p3_folds.append(p3_a.squeeze(0).cpu().numpy())
            else:
                p3_folds.append((0.5 * (p3_base_1 + p3_base_2)).squeeze(0).cpu().numpy())

            # 5-Class (V8-1b Residual LatentAdapterHeads -> P9->P5)
            if f_idx < len(self.v8_folds_5c):
                self.v8_adapter_model.load_state_dict(self.v8_folds_5c[f_idx]["adapter_state"])
                self.v8_adapter_model.eval()
                bl3, bl9, blc = self.v8_adapter_model(z_tta)
                _, p5_b, _ = decode_multitask_probs(bl3, bl9, blc)
                p5_folds.append(p5_b.squeeze(0).cpu().numpy())
            else:
                p5_folds.append((0.5 * (p5_base_1 + p5_base_2)).squeeze(0).cpu().numpy())

        p3 = np.mean(p3_folds, axis=0)
        p3 = p3 / max(1e-8, float(p3.sum()))
        p5 = np.mean(p5_folds, axis=0)
        p5 = p5 / max(1e-8, float(p5.sum()))
        p9 = np.mean(p9_folds, axis=0)
        p9 = p9 / max(1e-8, float(p9.sum()))
        active = [f"SEF V8 ({n_folds}-Fold EffNetV2-M + DINOv2 ViT-S/14 + 2× TTA)"]
        return p3, p5, p9, active

    def _run_blind_inference(
        self, pil_img: Image.Image, age_months: float, gender: int, roi_lookup_id: Optional[str] = None
    ) -> Tuple[List[dict], str, np.ndarray, np.ndarray, np.ndarray, List[str]]:
        """
        STRICTLY BLIND MODEL INFERENCE (ZERO LABEL LEAKAGE):
        Uses ONLY (raw radiograph pixels, C2/C3/C4 ROI coordinates, chronological age, sex).
        NEVER accesses any ground-truth maturation stage (3/5/9).
        """
        boxes, det_source = self._detect_vertebrae(pil_img, patient_id=roi_lookup_id)
        roi_items, geom_34 = self._crop_and_extract(pil_img, boxes)

        if self.v8_ready:
            p3, p5, p9, active_models = self._run_blind_inference_v8(
                pil_img, roi_items, geom_34, age_months, gender
            )
            return roi_items, det_source, p3, p5, p9, active_models

        glob_t = self.eval_tf(letterbox_rgb(pil_img, 256)).unsqueeze(0).to(self.device)
        rois_t = (
            torch.stack([self.eval_tf(item["letterbox_pil"]) for item in roi_items], dim=0)
            .unsqueeze(0)
            .to(self.device)
        )
        clin_12 = build_clinical_12(age_months, gender, self.age_mean, self.age_std)
        tab_raw = np.concatenate([clin_12, geom_34]).astype(np.float32)
        tab_norm = (tab_raw - self.tab_mean) / self.tab_scale
        tab_t = torch.tensor(tab_norm, dtype=torch.float32, device=self.device).unsqueeze(0)

        p3_list, p5_list, p9_list, active_models = [], [], [], []
        g2 = F.interpolate(glob_t[:, :, 5:-5, 5:-5], size=glob_t.shape[2:], mode="bilinear", align_corners=False)
        B, N, C, RH, RW = rois_t.shape
        r2 = F.interpolate(
            rois_t.view(B * N, C, RH, RW)[:, :, 4:-4, 4:-4], size=(RH, RW), mode="bilinear", align_corners=False
        ).view(B, N, C, RH, RW)

        for m_name, mdl in [("ConvNeXt-Small", self.model_a), ("EfficientNetV2-S", self.model_b)]:
            if mdl is None:
                continue
            l3_1, l9_1, lc_1 = mdl(glob_t, rois_t, tab_t)
            l3_2, l9_2, lc_2 = mdl(g2, r2, tab_t)
            p3_1, p5_1, p9_1 = decode_multitask_probs(l3_1, l9_1, lc_1)
            p3_2, p5_2, p9_2 = decode_multitask_probs(l3_2, l9_2, lc_2)
            p3_list.append((0.5 * (p3_1 + p3_2)).squeeze(0).cpu().numpy())
            p5_list.append((0.5 * (p5_1 + p5_2)).squeeze(0).cpu().numpy())
            p9_list.append((0.5 * (p9_1 + p9_2)).squeeze(0).cpu().numpy())
            active_models.append(m_name)

        if not p3_list:
            raise RuntimeError("Cephalometric classification model weights not found.")

        p3_raw = np.mean(p3_list, axis=0)
        p3 = p3_raw.copy()
        p3[1] *= 2.38
        p3 = p3 / max(1e-8, float(p3.sum()))
        p5 = np.mean(p5_list, axis=0)
        p9 = np.mean(p9_list, axis=0)
        return roi_items, det_source, p3, p5, p9, active_models

    @torch.no_grad()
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
            float(demo["age_months"]) if demo else self.age_mean
        )
        used_gender = int(gender) if gender is not None else (
            int(demo["gender"]) if demo else 0
        )

        # STEP B: Strictly blind forward pass (image + ROI coords + age + sex ONLY -> frozen predictions)
        roi_items, det_source, p3, p5, p9, active_models = self._run_blind_inference(
            pil_img, used_age, used_gender, roi_lookup_id=inferred_pid or None
        )
        pred3, pred5, pred9 = int(np.argmax(p3)), int(np.argmax(p5)), int(np.argmax(p9))

        clean_rois = []
        for item in roi_items:
            d = dict(item)
            d.pop("letterbox_pil", None)
            clean_rois.append(d)

        # STEP C (POST-INFERENCE ONLY): Ground-truth lookup purely for Step 3 comparison table
        gt_record = self.gt_index.get(inferred_pid) if inferred_pid else None
        if gt_record:
            comparison = {
                "found": True,
                "source": "Hand–Wrist Reference (Post-Inference Verification Only)",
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
        else:
            comparison = {
                "found": False,
                "source": "External Case (No Reference Record)",
                "ground_truth": None,
            }

        return {
            "modality": "SEF",
            "mode_label": "Live Model Inference",
            "is_live_model": True,
            "patient_id": inferred_pid or "External Case",
            "image_meta": {"width": W, "height": H, "filename": filename or f"{inferred_pid}.jpg"},
            "clinical_inputs": {
                "age_months": round(used_age, 1),
                "age_years": round(used_age / 12.0, 1),
                "gender": used_gender,
                "gender_label": "Male" if used_gender == 1 else "Female",
                "from_excel": demo is not None and age_months is None,
            },
            "step1_detection": {
                "detector": det_source,
                "original_image_b64": pil_to_base64_jpeg(resize_preserve_aspect(pil_img, 1100)),
                "aspect_ratio": round(W / max(1, H), 4),
                "regions": clean_rois,
            },
            "step2_staging": {
                "architecture": " + ".join(active_models) + " (Dual-Stream + Ref [34])",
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
