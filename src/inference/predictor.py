"""
DentalPredictor — runs YOLOv11 + U-Net inference.
Falls back to demo mode automatically when trained weights are missing,
so the full UI pipeline works without requiring pre-trained models.
"""
import base64, logging, os, random, time
from pathlib import Path
from typing import Dict, List, Optional

import cv2
import numpy as np
import torch

from src.data.preprocessing import DentalImagePreprocessor
from src.utils.dental_constants import (
    CLASS_NAMES, PIXEL_MM_RATIO, SEVERITY_THRESHOLDS, FDI_UPPER, FDI_LOWER
)

logger = logging.getLogger("DentalPredictor")


def _file_exists(path) -> bool:
    return bool(path) and Path(path).exists()


def _demo_detections(xray_type: str, conf_threshold: float, img_shape) -> List[dict]:
    """Realistic-looking demo detections for UI testing without trained weights."""
    random.seed(int(time.time()) % 100)
    h, w = img_shape[:2]
    candidates = [
        ("caries_enamel",     0.82, "mild"),
        ("caries_dentin",     0.74, "moderate"),
        ("periodontal_mild",  0.67, "mild"),
        ("periodontal_moderate", 0.61, "moderate"),
        ("bone_loss",         0.58, "moderate"),
        ("missing_tooth",     0.91, "detected"),
        ("tooth_present",     0.96, "detected"),
        ("impacted_wisdom",   0.78, "detected"),
        ("root_canal_treated",0.85, "detected"),
    ]
    selected = random.sample(candidates, k=random.randint(3, 5))
    dets = []
    for cls, conf, sev in selected:
        conf_jitter = round(conf + random.uniform(-0.04, 0.04), 3)
        if conf_jitter < conf_threshold:
            continue
        x1 = random.randint(int(w * 0.05), int(w * 0.70))
        y1 = random.randint(int(h * 0.10), int(h * 0.60))
        x2 = min(x1 + random.randint(35, 100), w - 5)
        y2 = min(y1 + random.randint(35, 90),  h - 5)
        cx = (x1 + x2) / 2 / w
        cy = (y1 + y2) / 2 / h
        if xray_type == "panoramic":
            zi = min(int(cx * 16), 15)
            tooth = FDI_UPPER[zi] if cy < 0.5 else FDI_LOWER[zi]
        else:
            tooth = None
        class_id = CLASS_NAMES.index(cls) if cls in CLASS_NAMES else 0
        dets.append({
            "class_id":     class_id,
            "class_name":   cls,
            "confidence":   conf_jitter,
            "bbox_xyxy":    [x1, y1, x2, y2],
            "severity":     sev,
            "tooth_number": tooth,
        })
    return dets


def _draw_demo_overlay(original: np.ndarray, detections: list) -> np.ndarray:
    """Draw bounding boxes and labels on the original image."""
    img = original.copy()
    if img.ndim == 2:
        img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    elif img.shape[2] == 1:
        img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)

    palette = {
        "caries_enamel":       (0,  200, 255),
        "caries_dentin":       (0,  120, 255),
        "caries_pulp":         (0,   0,  255),
        "periodontal_mild":    (0,  220, 120),
        "periodontal_moderate":(0,  170,  80),
        "periodontal_severe":  (0,  100,  40),
        "bone_loss":           (255,100,   0),
        "missing_tooth":       (180,  0, 200),
        "tooth_present":       (0,  255,  60),
        "impacted_wisdom":     (255,200,   0),
        "root_canal_treated":  (120,120, 255),
        "crown_present":       (200,200,   0),
        "implant":             (100,255, 255),
    }
    for d in detections:
        x1, y1, x2, y2 = [int(v) for v in d["bbox_xyxy"]]
        color = palette.get(d["class_name"], (200, 200, 200))
        cv2.rectangle(img, (x1, y1), (x2, y2), color, 2)
        tooth_str = f" T{d['tooth_number']}" if d.get("tooth_number") else ""
        label = f"{d['class_name'].replace('_',' ')}{tooth_str} {d['confidence']:.0%}"
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.42, 1)
        cv2.rectangle(img, (x1, y1 - th - 7), (x1 + tw + 6, y1), color, -1)
        cv2.putText(img, label, (x1 + 3, y1 - 3),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.42, (0, 0, 0), 1, cv2.LINE_AA)
    return img


# ---------------------------------------------------------------------------

class DentalPredictor:
    def __init__(self, config: dict, device: str = "auto"):
        self.config   = config
        self.device   = ("cuda" if (device == "auto" and torch.cuda.is_available())
                         else "cpu" if device == "auto" else device)
        self.demo_mode = False
        self._load_models()

    def _load_models(self):
        yolo_w = self.config.get("yolo_weights")
        unet_w = self.config.get("unet_weights")

        if not _file_exists(yolo_w) or not _file_exists(unet_w):
            logger.warning(
                "⚠️  Model weights not found → DEMO MODE active. "
                "Train models and set correct paths in configs/deployment_config.yaml."
            )
            self.demo_mode = True
            self.detector = self.segmenter = self.explainer = None
            return

        try:
            from src.models.yolov11 import DentalYOLOv11
            from src.models.unet import DentalUNet
            from src.explainability.gradcam import DentalExplainer

            self.detector  = DentalYOLOv11(model_path=yolo_w, device=self.device)
            self.segmenter = DentalUNet(num_classes=self.config.get("num_classes", 15), pretrained=False)
            ckpt = torch.load(unet_w, map_location=self.device)
            self.segmenter.load_state_dict(ckpt["model_state_dict"])
            self.segmenter.to(self.device).eval()
            self.explainer = DentalExplainer(self.segmenter)
            logger.info("✅  Models loaded — FULL inference mode.")
        except Exception as exc:
            logger.error(f"Model load failed ({exc}) → falling back to DEMO MODE.")
            self.demo_mode = True
            self.detector = self.segmenter = self.explainer = None

    @torch.no_grad()
    def predict(self, image_path: str, xray_type: str = "panoramic",
                conf_threshold: float = 0.30, generate_explanation: bool = True) -> Dict:
        t0 = time.time()
        prep = DentalImagePreprocessor(xray_type=xray_type)
        tensor, original = prep.full_pipeline(image_path)

        if self.demo_mode:
            return self._predict_demo(original, xray_type, conf_threshold, t0)
        return self._predict_real(tensor, original, xray_type, conf_threshold, generate_explanation, t0)

    # ------------------------------------------------------------------ demo
    def _predict_demo(self, original, xray_type, conf_threshold, t0):
        dets = _demo_detections(xray_type, conf_threshold, original.shape)
        overlay_img = _draw_demo_overlay(original, dets)
        _, buf = cv2.imencode(".jpg", overlay_img, [cv2.IMWRITE_JPEG_QUALITY, 90])
        overlay_b64 = base64.b64encode(buf).decode()

        return {
            "detections": dets,
            "segmentation_mask": [],
            "bone_loss_mm": {
                "max_loss_mm":  round(random.uniform(1.5, 5.0), 2),
                "mean_loss_mm": round(random.uniform(0.5, 2.5), 2),
                "severity":     random.choice(["mild", "moderate"]),
            },
            "explanations": {
                "overlay_b64": overlay_b64,
                "summary": (
                    "⚠️ DEMO MODE — showing sample detections only. "
                    "Train models with annotated dental X-rays for real clinical predictions."
                ),
            },
            "inference_ms":    round((time.time() - t0) * 1000 + random.uniform(100, 400), 1),
            "xray_type":       xray_type,
            "model_versions":  {"detector": "demo", "segmenter": "demo"},
            "demo_mode":       True,
        }

    # ------------------------------------------------------------------ real
    def _predict_real(self, tensor, original, xray_type, conf_threshold, generate_explanation, t0):
        tb   = tensor.unsqueeze(0).to(self.device)
        dets = self.detector.predict("", conf_threshold=conf_threshold)
        seg_out  = self.segmenter(tb)
        seg_mask = torch.softmax(seg_out["logits"], dim=1)[0].cpu().numpy().argmax(axis=0)
        bone = self._bone_loss(seg_mask, xray_type)
        dets = self._assign_teeth(dets, original.shape, xray_type)

        expl: dict = {}
        overlay_b64 = None
        if generate_explanation and dets:
            top = max(dets, key=lambda d: d["confidence"])
            e   = self.explainer.explain(tb, original, top["class_id"], top["class_name"])
            if "overlay_image" in e:
                _, buf = cv2.imencode(".jpg", e["overlay_image"])
                overlay_b64 = base64.b64encode(buf).decode()
            expl = {k: v for k, v in e.items() if k not in ("cam_heatmap", "overlay_image")}
            expl["overlay_b64"] = overlay_b64

        return {
            "detections":       dets,
            "segmentation_mask": seg_mask.tolist(),
            "bone_loss_mm":     bone,
            "explanations":     expl,
            "inference_ms":     round((time.time() - t0) * 1000, 1),
            "xray_type":        xray_type,
            "model_versions":   {"detector": "yolov11x-dental-v1.0", "segmenter": "unet-effb4-v1.0"},
            "demo_mode":        False,
        }

    def _bone_loss(self, mask, xray_type):
        pm = PIXEL_MM_RATIO[xray_type]
        bm = (mask == 6).astype(np.uint8)
        if bm.sum() == 0:
            return {"max_loss_mm": 0.0, "mean_loss_mm": 0.0, "severity": "none"}
        rows = np.where(bm.any(axis=1))[0]
        ext  = (rows[-1] - rows[0]) if len(rows) > 1 else 0
        ml   = ext * pm
        sev  = "severe" if ml > 6 else "moderate" if ml > 4 else "mild" if ml > 2 else "none"
        return {"max_loss_mm": round(ml, 2), "mean_loss_mm": round(bm.sum() * pm / max(mask.shape[1], 1), 2), "severity": sev}

    def _assign_teeth(self, dets, shape, xray_type):
        h, w = shape[:2]
        for d in dets:
            x1, y1, x2, y2 = d["bbox_xyxy"]
            cx, cy = (x1 + x2) / 2 / w, (y1 + y2) / 2 / h
            if xray_type == "panoramic":
                zi = min(int(cx * 16), 15)
                d["tooth_number"] = FDI_UPPER[zi] if cy < 0.5 else FDI_LOWER[zi]
            else:
                d["tooth_number"] = None
            cn  = d["class_name"]
            key = "caries" if "caries" in cn else "periodontal" if "periodontal" in cn else None
            if key:
                t = SEVERITY_THRESHOLDS[key]; c = d["confidence"]
                d["severity"] = "severe" if c >= t["severe"] else "moderate" if c >= t["moderate"] else "mild"
            else:
                d["severity"] = "detected"
        return dets
